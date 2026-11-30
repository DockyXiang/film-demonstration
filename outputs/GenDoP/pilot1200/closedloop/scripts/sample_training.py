"""Collect July-native training rollouts without reading reference poses or tokens."""
import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT.parent
sys.path.insert(0, str(PILOT / "aligned/scripts"))
from evaluate_aligned import LENGTH, bin_scores, load_adapter, old, rollout

SCHEMA = 1
MANIFEST_HASH = "08376a40462ca8a14add7f1a2a1d1f2db591054c95448cbc0c28d08cdfa76142"


def seed_for(clip, round_number):
    seed_key = f"{old.SEED}/train-rollout/{round_number}/{clip}"
    return int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:4], "little")


@torch.inference_mode()
def collect(model, adapter, requests, seeds):
    captions = [r[0] for r in requests]
    image_values = np.stack([r[1] for r in requests]).astype(np.float32)
    images = torch.from_numpy(image_values).cuda()
    batch = len(seeds)
    rngs = [torch.Generator(device="cuda").manual_seed(s) for s in seeds]
    actions = torch.empty((batch, LENGTH + 1), device="cuda", dtype=torch.long)
    logps = torch.empty_like(actions, dtype=torch.float32)
    hidden_states = torch.empty((batch, LENGTH, 1024), device="cuda", dtype=torch.float16)
    base_logits = torch.empty((batch, LENGTH, 260), device="cuda", dtype=torch.float16)
    support = torch.empty_like(base_logits, dtype=torch.bool)
    pos = torch.arange(LENGTH, device="cuda")
    ids = torch.full((batch, 1), model.opt.bos_token_id, device="cuda", dtype=torch.long)
    cache = None
    with torch.autocast("cuda", dtype=torch.float16):
        core = model.mesh_decoder.model
        cond = model.encode_cond(captions)["cond_embeds"]
        first = torch.cat((cond, core.embd(ids)), dim=1)
        for step in range(LENGTH + 1):
            if step == 0:
                result = core(inputs_embeds=first, use_cache=True)
            else:
                result = core(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            h = result.last_hidden_state[:, -1:, :]
            raw = model.mesh_decoder.lm_head(h)[:, 0]
            delta = None
            if step < LENGTH:
                hidden_states[:, step].copy_(h[:, 0])
                base_logits[:, step].copy_(raw)
                with torch.autocast("cuda", enabled=False):
                    delta = adapter(h.float(), images, pos[step:step+1])[:, 0]
            scores = bin_scores(raw.float(), step, "july", delta)
            cutoff = scores.topk(10, dim=1).values[:, -1:]
            allowed = scores >= cutoff
            if step < LENGTH:
                support[:, step] = allowed
            probs = torch.softmax(scores.masked_fill(~allowed, -torch.inf), dim=1)
            ids = torch.cat([torch.multinomial(row[None], 1, generator=rng)
                             for row, rng in zip(probs, rngs)])
            actions[:, step] = ids[:, 0]
            logps[:, step] = probs.gather(1, ids).squeeze(1).log()
    return dict(h=hidden_states.cpu().numpy(), logits=base_logits.cpu().numpy(),
                native_ids=actions.short().cpu().numpy(), behavior_logp=logps.cpu().numpy(),
                support_bits=np.packbits(support.cpu().numpy(), axis=-1, bitorder="little"),
                visual=image_values)


def matches(path, seed, checkpoint, batch_size):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as data:
        return (int(data["schema"]) == SCHEMA and str(data["checkpoint_sha256"]) == checkpoint
                and int(data["seed"]) == seed and int(data["batch_size"]) == batch_size)


def collect_split(model, adapter, rows, split, args, checkpoint):
    out = ROOT / f"round{args.round}" / split
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records = []
    validated = False
    for i in range(0, len(rows), args.batch_size):
        keys = [r["clip_id"] for r in rows[i:i+args.batch_size]]
        paths = [out / (key + ".npz") for key in keys]
        seeds = [seed_for(k, args.round) for k in keys]
        if not all(matches(p, seed, checkpoint, args.batch_size) for p, seed in zip(paths, seeds)):
            requests = [old.request_for(k, True) for k in keys]
            data = collect(model, adapter, requests, seeds)
            assert np.isfinite(data["behavior_logp"]).all() and np.isfinite(data["logits"]).all()
            assert np.isfinite(data["h"]).all() and data["behavior_logp"].max() <= 1.e-6
            support = np.unpackbits(data["support_bits"], axis=-1, count=260, bitorder="little")
            assert np.take_along_axis(support, data["native_ids"][:, :300, None], axis=-1).all()
            if not validated:
                official = rollout(model, [r[0] for r in requests], seeds, "july", adapter,
                                   torch.from_numpy(data["visual"]).cuda())
            for j, (path, key, seed) in enumerate(zip(paths, keys, seeds)):
                ids = data["native_ids"][j]
                eos = np.flatnonzero(ids == model.opt.eos_token_id)
                length = int(eos[0] + 1) if len(eos) else len(ids)
                if not validated:
                    np.testing.assert_array_equal(official[j], ids[:length])
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, **{k: v[j] for k, v in data.items()}, length=length, split=split,
                         seed=seed, round=args.round, checkpoint_sha256=checkpoint,
                         clip_id=key, batch_size=args.batch_size, schema=SCHEMA)
                tmp.replace(path)
            validated = True
        for key, path, seed in zip(keys, paths, seeds):
            with np.load(path, allow_pickle=False) as d:
                records.append((key, seed, int(d["length"])))
        if i == 0 or len(records) % 100 < args.batch_size or len(records) == len(rows):
            print(f"round {args.round} {split} {len(records)}/{len(rows)}", flush=True)
    old.save_json(out / "summary.json", {
        "split": split, "round": args.round, "count": len(records),
        "policy_sha256": checkpoint, "dataset_manifest_sha256": MANIFEST_HASH,
        "elapsed_seconds": time.perf_counter()-started, "batch_size":args.batch_size,
        "early_eos":sum(n < LENGTH + 1 for _, _, n in records),
        "reference_check": "one full batch per freshly generated split matched existing July rollout token for token",
        "geometry_slots":LENGTH, "max_returned_tokens":LENGTH + 1,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, choices=(1, 2), required=True)
    parser.add_argument("--split", choices=("A", "B", "both"), default="both")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    manifest = PILOT / "data/manifest.csv"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST_HASH
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        splits = {"A": [], "B": []}
        for row in csv.DictReader(f):
            if row["split"] in splits:
                splits[row["split"]].append(row)
    assert len(splits["A"]) == 800 and len(splits["B"]) == 200
    model = old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    adapter = load_adapter(args.checkpoint).eval().requires_grad_(False).cuda()
    fingerprint = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    for split in (("A", "B") if args.split == "both" else (args.split,)):
        collect_split(model, adapter, sorted(splits[split], key=lambda r: r["clip_id"]),
                      split, args, fingerprint)


if __name__ == "__main__":
    main()
