"""Pre-specified residual-strength calibration using only DataDoP feedback split B."""
import argparse
import copy
import csv
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from geometry_objective import PILOT, trajectory_cost
from evaluate_aligned import load_adapter, old, rollout
from train_adapters import atomic_checkpoint

ROOT = PILOT / "closedloop"
OUT = ROOT / "calibration_B"
GRID = (0., .25, .5, 1.)
BATCH = 8


def feedback_clips():
    manifest = PILOT / "data/manifest.csv"
    split_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if split_hash != "08376a40462ca8a14add7f1a2a1d1f2db591054c95448cbc0c28d08cdfa76142":
        raise ValueError("Expected the original 800/200/200 split")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == "B"), key=lambda x: x["clip_id"])
    assert len(rows) == len({r["source_id"] for r in rows}) == 200
    return [r["clip_id"] for r in rows], split_hash


def scaled_adapter(source, alpha):
    adapter = copy.deepcopy(source)
    head = adapter.correction[-1]
    if not isinstance(head, torch.nn.Linear) or head.out_features != 257:
        raise ValueError("Expected a 257-bin residual output head")
    with torch.no_grad():
        head.weight.mul_(alpha)
        head.bias.mul_(alpha)
    return adapter.requires_grad_(False).eval()


def check_scaling(source, model, alpha):
    gen = torch.Generator().manual_seed(173)
    h = torch.randn((2, 10, 1024), generator=gen)
    image = torch.randn((2, 512), generator=gen)
    pos = torch.arange(10)
    with torch.no_grad():
        torch.testing.assert_close(model(h, image, pos), source(h, image, pos) * alpha)


def trajectories(model, adapter, clips, alpha, source_hash, split_hash):
    name = f"strength_{alpha:g}.npz"
    target = OUT / name
    seeds = np.array([old.stable_seed(c) for c in clips], dtype=np.int64)
    if target.exists():
        with np.load(target, allow_pickle=False) as cache:
            if (str(cache["source_hash"]) == source_hash and str(cache["split_hash"]) == split_hash
                    and str(cache["protocol"]) == "july-batch8" and np.array_equal(cache["clips"], clips)
                    and np.array_equal(seeds, cache["seeds"]) and float(cache["alpha"]) == alpha):
                return [row[:int(n)] for row, n in zip(cache["ids"], cache["lengths"])]
    predictions = []
    for i in range(0, len(clips), BATCH):
        inputs = [old.request_for(c, need_image=alpha != 0) for c in clips[i:i+BATCH]]
        captions = [entry[0] for entry in inputs]
        visuals = None if alpha == 0 else torch.tensor(np.stack([entry[1] for entry in inputs]),
                                                        device="cuda", dtype=torch.float32)
        predictions.extend(rollout(model, captions, seeds[i:i+BATCH].tolist(), "july",
                                   None if alpha == 0 else adapter, visuals))
        if i % (BATCH * 5) == 0:
            print(f"B strength={alpha:g} {i+BATCH}/{len(clips)}", flush=True)
    ids = np.full((len(clips), 301), -1, dtype=np.int16)
    lengths = np.array([len(row) for row in predictions])
    for i, row in enumerate(predictions):
        ids[i, :len(row)] = row
    tmp = target.with_suffix(".part.npz")
    np.savez_compressed(tmp, clips=np.array(clips), ids=ids, lengths=lengths, seeds=seeds,
                        split_hash=split_hash, source_hash=source_hash, alpha=alpha, protocol="july-batch8")
    tmp.replace(target)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/meta.pt")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    clips, split_hash = feedback_clips()
    source = load_adapter(args.checkpoint).requires_grad_(False).eval()
    source_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    for strength in GRID:
        check_scaling(source, scaled_adapter(source, strength), strength)
    if args.check_only:
        print("CPU OK: 200 B sources; frozen output head scales exact logits for all four strengths")
        return

    output_model = ROOT / "models/calibrated.pt"
    OUT.mkdir(parents=True, exist_ok=True)
    model = old.build_model(geometry_token_offset=0)
    references = {}
    for key in clips:
        with np.load(PILOT / "aligned/features" / (key + ".npz")) as data:
            references[key] = data["c2w"]
    trial_rows, aggregate = [], {}
    for alpha in GRID:
        start = time.perf_counter()
        adapter = None if alpha == 0 else scaled_adapter(source, alpha).cuda()
        predictions = trajectories(model, adapter, clips, alpha, source_hash, split_hash)
        del adapter
        records = []
        for key, ids in zip(clips, predictions):
            value, ade, angle, valid = trajectory_cost(ids, references[key])
            records.append(dict(clip_id=key, seed=old.stable_seed(key), alpha=alpha, valid=valid,
                                cost=value, position_ade=ade if valid else None,
                                angle_deg=angle if valid else None))
        valid = [r for r in records if r["valid"]]
        aggregate[alpha] = dict(attempted=len(records), valid=len(valid),
                                mean_cost=float(np.mean([r["cost"] for r in records])),
                                mean_ADE=float(np.mean([r["position_ade"] for r in valid])) if valid else None,
                                mean_angle_deg=float(np.mean([r["angle_deg"] for r in valid])) if valid else None,
                                elapsed_sec=round(time.perf_counter()-start, 2))
        trial_rows.extend(records)
        print("B", alpha, aggregate[alpha], flush=True)
    picked = min(GRID, key=lambda a: (aggregate[a]["mean_cost"], a))
    winner = scaled_adapter(source, picked)
    payload = dict(width=winner.correction[-1].in_features, state_dict=winner.state_dict(), variant="closedloop_calibrated",
                   seed=old.SEED, residual_strength=picked, source_sha256=source_hash, calibration_split="B")
    atomic_checkpoint(payload, output_model)
    check_scaling(source, load_adapter(output_model), picked)
    tmp = OUT / "per_clip.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(trial_rows[0]))
        writer.writeheader()
        writer.writerows(trial_rows)
    tmp.replace(OUT / "per_clip.csv")
    old.save_json(OUT / "summary.json", dict(split="B", n=200, grid=list(GRID), batch_size=BATCH,
                 rule="minimum mean ADE + angle_deg / 180, invalid cost 6; ties favor smaller residual",
                 checkpoint_sha256=source_hash, split_sha256=split_hash, methods=aggregate, selected=picked,
                 selected_sha256=hashlib.sha256(output_model.read_bytes()).hexdigest()))
    print("B-selected residual strength", picked, flush=True)


if __name__ == "__main__":
    main()
