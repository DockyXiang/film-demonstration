"""Evaluate the July decoding convention and a fixed-length numerical-bin decoder."""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "scripts"))
import evaluate as old
from train_adapters import load_adapter

DIRS = {"full": ROOT / "evaluation", "july": ROOT / "historical_eval"}
LENGTH = 300
CODEC = "raw-native-bin-v1"


def bin_scores(scores, step, protocol, delta=None):
    # Preserve native categorical RNG lanes for pairing with the released decoder.
    if delta is not None:
        scores[:, :257] += delta[:, 3:260]
    if protocol == "full":
        scores[:, 257:] = -torch.inf
    else:
        scores[:, :2] = -torch.inf
        if step % 10 != 1:
            scores[:, 2] = -torch.inf
    return scores


@torch.inference_mode()
def rollout(model, captions, seeds, protocol, adapter=None, images=None, device="cuda"):
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    ids = torch.full((len(seeds), 1), model.opt.bos_token_id, device=device, dtype=torch.long)
    count = LENGTH + (protocol == "july")
    output = torch.empty((len(seeds), count), device=device, dtype=torch.long)
    positions = torch.arange(LENGTH, device=device)
    with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext():
        condition = model.encode_cond(captions)["cond_embeds"]
        core = model.mesh_decoder.model
        first = torch.cat((condition, core.embd(ids)), dim=1)
        cache = None
        for step in range(count):
            if step == 0:
                result = core(inputs_embeds=first, use_cache=True)
            else:
                result = core(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            hidden = result.last_hidden_state[:, -1:, :]
            scores = model.mesh_decoder.lm_head(hidden)[:, 0].float()
            delta = None
            if adapter is not None and step < LENGTH:
                with torch.autocast("cuda", enabled=False):
                    delta = adapter(hidden.float(), images, positions[step:step + 1])[:, 0]
            scores = bin_scores(scores, step, protocol, delta)
            cutoff = scores.topk(10, dim=1).values[:, -1:]
            probs = torch.softmax(scores.masked_fill(scores < cutoff, -torch.inf), dim=1)
            ids = torch.cat([
                torch.multinomial(row[None], 1, generator=rng)
                for row, rng in zip(probs, rngs)
            ])
            output[:, step] = ids[:, 0]
    native = []
    for row in output.cpu().numpy():
        eos = np.flatnonzero(row == 2) if protocol == "july" else []
        native.append(row[:eos[0] + 1] if len(eos) else row)
    return native


def decode(native, protocol):
    if len(native) != LENGTH + (protocol == "july"):
        return None, "early_eos_or_wrong_length"
    q = np.asarray(native[:LENGTH], dtype=np.float64).reshape(30, 10)
    if (q < (3 if protocol == "july" else 0)).any() or (q > (259 if protocol == "july" else 256)).any():
        return None, "invalid_native_id"
    # July infer.py applies the affine inverse without clipping to 0..256.
    quat = q[:, :4] / 128. - 1.
    if (np.linalg.norm(quat, axis=1) == 0).any():
        return None, "zero_quaternion"
    if (q[:, 7:9] <= 0).any():
        return None, "nonpositive_focal"
    poses = np.repeat(np.eye(4)[None], 30, axis=0)
    poses[:, :3, :3] = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    poses[:, :3, 3] = q[:, 4:7] / 128. - 1.
    return poses, "valid"


def store_rollout(path, native, protocol, seed, fingerprint):
    path.parent.mkdir(parents=True, exist_ok=True)
    poses, status = decode(native, protocol)
    native = np.asarray(native, dtype=np.int16)
    n_geometry = min(len(native), LENGTH)
    if protocol == "july" and len(native) and native[-1] == 2:
        n_geometry = min(n_geometry, len(native) - 1)
    bins = native[:n_geometry]
    # raw_ids stores external q+3 when defined; historical off-domain samples have
    # no legal external ID and remain available in native_ids and raw_bins.
    external = np.where(bins <= 256, bins + 3, -1).astype(np.int16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, raw_ids=external, native_ids=native, raw_bins=bins, seed=seed,
        status=status, out_of_range_bins=int(np.sum(bins > 256)), protocol=protocol,
        checkpoint_sha256=fingerprint, codec=CODEC,
        normalized_c2w=(np.empty((0, 4, 4)) if poses is None else poses).astype(np.float32),
    )
    tmp.replace(path)


def reference_check(model, protocol):
    caption = old.read_json(old.GENDOP / "assets/examples/text_rgbd/case3_caption.json")["Movement"]
    seed = 173
    torch.manual_seed(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        if protocol == "july":
            reference = np.asarray(model.generate([caption])[0]) + 3
        else:
            # Independent HF generation exercises the raw checkpoint, bypassing this
            # script's KV loop, masking, top-k, RNG, output conversion and adapter.
            cond = model.encode_cond([caption])["cond_embeds"]
            bos = torch.full((1, 1), model.opt.bos_token_id, dtype=torch.long, device=cond.device)
            prefix = torch.cat((cond, model.mesh_decoder.model.embd(bos)), dim=1)
            reference = model.mesh_decoder.generate(
                inputs_embeds=prefix,
                num_tokens=torch.full((1,), LENGTH + 2 + model.opt.num_cond_tokens, device=cond.device),
                pad_token_id=model.opt.pad_token_id, bos_token_id=model.opt.bos_token_id,
                eos_token_id=[], max_new_tokens=LENGTH, do_sample=True, top_k=10,
                prefix_allowed_tokens_fn=lambda batch, tokens: list(range(257)),
            )[0].cpu().numpy()
    actual = rollout(model, [caption], [seed], protocol)[0]
    np.testing.assert_array_equal(actual, reference)
    return {"reference": "HF native-row categorical generation, official case3 Movement",
            "seed": seed, "identical_native_tokens": len(reference)}


def run_method(model, rows, method, protocol, batch_size, *, out=None, checkpoint=None):
    out = DIRS[protocol] if out is None else out
    adapter = None
    if method == "baseline":
        fingerprint = "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab"
    else:
        ckpt = ROOT / "models" / f"{method}.pt" if checkpoint is None else checkpoint
        fingerprint = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        adapter = load_adapter(ckpt).requires_grad_(False).eval().cuda()
    path_for = lambda clip: out / "rollouts" / method / f"{clip}.npz"
    generated = verified = 0
    start = time.perf_counter()
    for i in range(0, len(rows), batch_size):
        clips = [r["clip_id"] for r in rows[i:i + batch_size]]
        matched = []
        for clip in clips:
            path = path_for(clip)
            ok = False
            if path.exists():
                with np.load(path, allow_pickle=False) as d:
                    ok = (str(d["checkpoint_sha256"]) == fingerprint and str(d["codec"]) == CODEC
                          and str(d["protocol"]) == protocol and int(d["seed"]) == old.stable_seed(clip))
            matched.append(ok)
        # Always preserve manifest batch peers, even for partially completed batches.
        if not all(matched):
            requests = [old.request_for(c, adapter is not None) for c in clips]
            seeds = [old.stable_seed(c) for c in clips]
            images = None if adapter is None else torch.tensor(
                np.stack([r[1] for r in requests]), device="cuda", dtype=torch.float32)
            samples = rollout(model, [r[0] for r in requests], seeds, protocol, adapter, images)
            for clip, native, seed in zip(clips, samples, seeds):
                store_rollout(path_for(clip), native, protocol, seed, fingerprint)
            generated += len(clips)
        if method == "baseline" and protocol == "july":
            for clip in clips:
                with np.load(path_for(clip)) as curr, np.load(old.traj_path("baseline", clip)) as orig:
                    np.testing.assert_array_equal(curr["native_ids"], orig["raw_ids"])
                    verified += 1
        if i % (batch_size * 5) == 0 or i + batch_size >= len(rows):
            print(f"{protocol}/{method} {min(i + batch_size, len(rows))}/{len(rows)}", flush=True)
    return {"protocol": protocol, "method": method, "batch_size": batch_size, "new_rollouts": generated,
            "verified_old_native_sequences": verified, "seconds": round(time.perf_counter() - start, 2),
            "checkpoint_sha256": fingerprint}


def summarize(rows, methods, protocol):
    out = DIRS[protocol]
    scores = {}
    july_rendered = {}
    for method in methods:
        records = {}
        for r in rows:
            clip = r["clip_id"]
            with np.load(out / "rollouts" / method / f"{clip}.npz", allow_pickle=False) as d:
                row = dict(method=method, clip_id=clip, source_id=r["source_id"], seed=int(d["seed"]),
                           status=str(d["status"]), out_of_range_bins=int(d["out_of_range_bins"]))
                if row["status"] == "valid":
                    row.update(old.geometry_metrics(d["normalized_c2w"], old.read_groundtruth(clip)))
                if protocol == "july":
                    rendered = dict(row)
                    if row["status"] == "early_eos_or_wrong_length":
                        # July infer.py substitutes a stationary identity trajectory
                        # for a short generation; keep such clips invalid in main table.
                        rendered["status"] = "valid"
                        rendered.update(old.geometry_metrics(np.tile(np.eye(4), (30, 1, 1)),
                                                              old.read_groundtruth(clip)))
                    july_rendered.setdefault(method, {})[clip] = rendered
            records[clip] = row
        scores[method] = records
    with (old.OUT / "per_clip.csv").open(encoding="utf-8-sig", newline="") as f:
        legacy = {r["clip_id"]: {**r, "method": "official_baseline",
                  **{m: float(r[m]) for m in old.METRICS if r[m]}} for r in csv.DictReader(f)
                  if r["method"] == "baseline"}
    assert set(legacy) == {r["clip_id"] for r in rows}
    scores["official_baseline"] = legacy
    with (out / "per_clip.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("method", "clip_id", "source_id", "seed", "status",
                                              "out_of_range_bins", *old.METRICS))
        writer.writeheader()
        for records in scores.values():
            writer.writerows(records.values())
    result = {
        "protocol": protocol, "n_test": len(rows), "n_sources": len({r["source_id"] for r in rows}),
        "convention": "30 keys. Same first-frame alignment, GT translation normalization and SO(3) degrees as original. Deltas left minus right; 4000 source-cluster bootstrap draws. Official baseline imported unchanged.",
        "methods": {}, "paired": {},
    }
    for method, records in scores.items():
        valid = [r for r in records.values() if r["status"] == "valid"]
        summary = {"valid": len(valid), "invalid_rate": 1 - len(valid) / len(rows),
                   "status_counts": dict(Counter(r["status"] for r in records.values())),
                   "mean": {m: float(np.mean([r[m] for r in valid])) if valid else None for m in old.METRICS}}
        if method != "official_baseline":
            summary.update(
                out_of_range_bins=sum(r["out_of_range_bins"] for r in records.values()),
                out_of_range_clips=sum(r["out_of_range_bins"] > 0 for r in records.values()),
                valid_within_quantizer=sum(r["out_of_range_bins"] == 0 for r in valid))
        result["methods"][method] = summary
    for i, left in enumerate(methods):
        for right in [*methods[:i], "official_baseline"]:
            result["paired"][f"{left}-{right}"] = old.paired(scores[left], scores[right])
    if protocol == "july":
        result["historical_decoder"] = {
            "source": "https://github.com/3DTopia/GenDoP/tree/08db28d7fb67985d7165705f93dd2d19bd7e53e1",
            "range": "July generate returns sampled IDs unchanged, with no assertion or clipping at 256.",
            "fallback": "July infer substitutes a stationary camera for early EOS. Main scores count early EOS as invalid; this section includes the historical fallback.",
            "means_with_fallback": {}, "paired_with_fallback": {},
        }
        for method, records in july_rendered.items():
            valid = [r for r in records.values() if r["status"] == "valid"]
            result["historical_decoder"]["means_with_fallback"][method] = dict(
                valid=len(valid), **{m: float(np.mean([r[m] for r in valid])) if valid else None for m in old.METRICS})
        if "baseline" in july_rendered and "meta" in july_rendered:
            result["historical_decoder"]["paired_with_fallback"]["meta-baseline"] = old.paired(
                july_rendered["meta"], july_rendered["baseline"])
    old.save_json(out / "summary.json", result)
    print(json.dumps(result["methods"]), flush=True)


def self_test():
    from types import SimpleNamespace as NS
    forced = np.resize(np.array([256, 128, 128, 128, 0, 1, 2, 64, 64, 256]), LENGTH)

    class Toy:
        def __init__(self):
            self.seen = []
        def embd(self, ids):
            assert ids.tolist() == [[1]]
            return ids[:, :, None].float()
        def __call__(self, inputs_embeds=None, input_ids=None, past_key_values=None, use_cache=False):
            step = len(self.seen)
            if step:
                assert input_ids.item() == forced[step - 1] and past_key_values == step - 1
            self.seen.append(step)
            return NS(last_hidden_state=torch.tensor([[[float(step)]]]), past_key_values=step)
    def head(h):
        out = torch.full((1, 1, 260), -10000.)
        out[0, 0, forced[int(h.item())]] = 10000.
        out[0, 0, 259] = 20000.
        return out
    core = Toy()
    model = NS(opt=NS(bos_token_id=1), mesh_decoder=NS(model=core, lm_head=head),
               encode_cond=lambda cond: {"cond_embeds": torch.zeros(1, 1, 1)})
    sampled = rollout(model, ["toy"], [123], "full", device="cpu")[0]
    np.testing.assert_array_equal(sampled, forced)
    poses, status = decode(sampled, "full")
    assert status == "valid"
    np.testing.assert_array_equal(poses[0, :3, :3], np.eye(3))
    np.testing.assert_array_equal(poses[0, :3, 3], np.array([0, 1, 2]) / 128. - 1.)
    assert set([0, 1, 2, 256]).issubset(set(sampled))
    full_delta = torch.arange(260)[None].float()
    scores = bin_scores(torch.zeros(1, 260), 0, "full", full_delta)
    torch.testing.assert_close(scores[0, :257], full_delta[0, 3:])
    assert scores[0, 257:].isneginf().all()
    july = bin_scores(torch.zeros(1, 260), 1, "july", full_delta)[0]
    assert july[:2].isneginf().all() and july[2] == 5 and (july[257:] == 0).all()
    assert bin_scores(torch.zeros(1, 260), 0, "july")[0, 2].isneginf()
    historical = np.maximum(forced, 3)
    historical[4:7] = [257, 258, 259]
    poses, status = decode(np.append(historical, 99), "july")
    assert status == "valid"
    np.testing.assert_array_equal(poses[0, :3, 3], np.array([257, 258, 259]) / 128. - 1.)
    assert decode(np.array([256, 2]), "july")[1] == "early_eos_or_wrong_length"
    print("CPU test passed: native BOS, all 300 native feedback IDs, boundary bins, identity pose and residual mapping.")


def infer(args, *, checkpoint=None):
    adapter = visual = None
    if args.variant != "baseline":
        import clip
        from PIL import Image
        encoder, preprocess = clip.load(str(old.WEIGHT_ROOT / "clip/ViT-B-32.pt"), device="cuda", jit=False)
        with torch.inference_mode(), Image.open(args.image) as im:
            visual = torch.nn.functional.normalize(encoder.encode_image(preprocess(im.convert("RGB"))[None].cuda()).float(), dim=-1)
        del encoder
        ckpt = ROOT / "models" / f"{args.variant}.pt" if checkpoint is None else checkpoint
        adapter = load_adapter(ckpt).requires_grad_(False).eval().cuda()
    native = rollout(old.build_model(), [args.text], [args.seed], args.protocol, adapter, visual)[0]
    poses, status = decode(native, args.protocol)
    if status != "valid":
        raise ValueError(status)
    bins = native[:LENGTH].reshape(30, 10)
    frames = [{"index": i, "transform_matrix": mat.tolist(), "fl_x": 20. * float(bins[i, 7]),
               "fl_y": 20. * float(bins[i, 8]), "scale_bin": int(bins[i, 9])}
              for i, mat in enumerate(old.canonical(poses, False))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    old.save_json(args.output, dict(model=args.variant, protocol=args.protocol, prompt=args.text, seed=args.seed,
                  position_units="GenDoP normalized translation, relative to the first predicted camera",
                  w=512, h=512, cx=256, cy=256, frames=frames))
    print(f"{args.variant} ({args.protocol}): {len(frames)} camera poses saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=DIRS, default="full")
    parser.add_argument("--methods", choices=old.METHODS, nargs="+", default=list(old.METHODS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--text")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", choices=old.METHODS, default="meta")
    parser.add_argument("--seed", type=int, default=old.SEED)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.text is not None:
        if args.output is None or (args.variant != "baseline" and args.image is None):
            parser.error("--text requires --output; adapters also require --image")
        return infer(args)
    rows = old.read_test()
    out = DIRS[args.protocol]
    out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        model = old.build_model()
        checks = reference_check(model, args.protocol)
        old.save_json(out / "sampler_check.json", checks)
        print(checks, flush=True)
        for method in args.methods:
            timing = run_method(model, rows, method, args.protocol, args.batch_size)
            with (out / "run_times.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(timing) + "\n")
    summarize(rows, args.methods, args.protocol)


if __name__ == "__main__":
    main()
