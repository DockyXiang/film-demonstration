"""Held-out, paired half-strength comparisons with the frozen July GenDoP sampler."""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
CLOSED = PILOT / "closedloop"
OUT = HERE / "evaluation"
sys.path.insert(0, str(CLOSED / "seed_check"))
import score as historical
from sample import reusable, shot_seed

ev = historical.ev
july = ev.july
ROOTS = historical.ROOTS
CONTROLS = ("plain", "uniform")
ARCHIVED = {"baseline": "baseline", "selector": "new_half"}
ARMS = ("baseline", *CONTROLS, "selector")
PAIRS = (("uniform", "plain"), ("selector", "uniform"), ("selector", "plain"),
         ("plain", "baseline"), ("uniform", "baseline"), ("selector", "baseline"))


def checkpoint(arm):
    return HERE / arm / "models/half.pt"


def verify_half(arm):
    full_path = HERE / arm / "round2/models/adapter.pt"
    source = torch.load(full_path, map_location="cpu", weights_only=True)["state_dict"]
    deployed = torch.load(checkpoint(arm), map_location="cpu", weights_only=True)
    assert deployed["residual_strength"] == 0.5 and deployed["source_sha256"] == ev.sha(full_path)
    assert deployed["variant"] == arm and source.keys() == deployed["state_dict"].keys()
    last_layer = {"correction.2.weight", "correction.2.bias"}
    assert last_layer.issubset(source)
    for name, tensor in source.items():
        target = tensor * 0.5 if name in last_layer else tensor
        assert torch.equal(deployed["state_dict"][name], target), (arm, name)
    return ev.sha(checkpoint(arm))


def rollout_path(root, arm, clip):
    if arm in ARCHIVED:
        return historical.rollout_file(root, ARCHIVED[arm], clip)
    return OUT / str(root) / "rollouts" / arm / (clip + ".npz")


def generate(model, adapter, arm, root, clips, fingerprint):
    started = time.perf_counter()
    written = 0
    for i in range(0, len(clips), 8):
        batch = clips[i:i + 8]
        paths = [rollout_path(root, arm, k) for k in batch]
        seeds = [shot_seed(root, k) for k in batch]
        if all(reusable(path, seed, fingerprint) for path, seed in zip(paths, seeds)):
            continue
        # Always generate the original eight batch peers, also when resuming a partial batch.
        captions, images = zip(*(ev.old.request_for(k, need_image=True) for k in batch))
        images = torch.tensor(np.stack(images), dtype=torch.float32, device="cuda")
        sequences = july.rollout(model, list(captions), seeds, "july", adapter, images)
        for path, seed, ids in zip(paths, seeds, sequences):
            july.store_rollout(path, ids, "july", seed, fingerprint)
        written += len(batch)
        if (i + 8) % 40 == 0:
            print(f"{root}/{arm}: {i + 8}/{len(clips)}", flush=True)
    status = dict(seed_root=root, arm=arm, total=len(clips), newly_generated=written,
                  seconds=round(time.perf_counter() - started, 3), checkpoint_sha256=fingerprint,
                  protocol="july", alpha=0.5, top_k=10, batch_size=8)
    folder = OUT / str(root)
    folder.mkdir(parents=True, exist_ok=True)
    timing = folder / (arm + "_timing.json")
    if written or not timing.is_file():
        ev.old.save_json(timing, status)
    print(status, flush=True)


def measurements(rows, arms, roots, fingerprints):
    records = {}
    saved = {}
    with (CLOSED / "seed_check/per_clip.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            saved[int(row["seed_root"]), row["arm"], row["clip_id"]] = row
    for item in rows:
        key = item["clip_id"]
        truth = ev.old.canonical(ev.old.read_groundtruth(key), True)
        for root in roots:
            for arm in arms:
                with np.load(rollout_path(root, arm, key), allow_pickle=False) as d:
                    assert (str(d["protocol"]), str(d["codec"]), str(d["checkpoint_sha256"])) == (
                        "july", july.CODEC, fingerprints[arm])
                    seed = shot_seed(root, key)
                    assert int(d["seed"]) == seed
                    poses, status = july.decode(d["native_ids"], "july")
                    assert status == str(d["status"])
                    row = dict(clip_id=key, source_id=item["source_id"], seed_root=root, seed=seed,
                               arm=arm, status=status, objective_all=6.0)
                    if poses is not None:
                        np.testing.assert_array_equal(poses.astype("float32"), d["normalized_c2w"])
                        dist, angle, axis = ev.curve(truth, d["normalized_c2w"].astype("float64"))
                        row.update(position_ade=float(dist.mean()), rotation_deg=float(angle.mean()),
                                   optical_axis_deg=float(axis.mean()), position_fde=float(dist[-1]),
                                   final_rotation_deg=float(angle[-1]))
                        row["objective_all"] = row["position_ade"] + row["rotation_deg"] / 180.
                if arm in ARCHIVED:
                    prior = saved[root, ARCHIVED[arm], key]
                    assert prior["source_id"] == item["source_id"] and prior["status"] == status
                    for metric in historical.METRICS:
                        if metric in row:
                            np.testing.assert_allclose(row[metric], float(prior[metric]), atol=1e-12, rtol=1e-12)
                records[root, arm, key] = row
    return records


def summarize(records, arms, roots, ids):
    methods = {}
    for arm in arms:
        rows = [records[s, arm, k] for k in ids for s in roots]
        statuses = Counter(r["status"] for r in rows)
        methods[arm] = dict(attempts=len(rows), valid=statuses["valid"], status_counts=dict(statuses),
            means={m:float(np.mean([r[m] for r in rows if m in r])) for m in historical.METRICS})
    pairs = {}
    for left, right in PAIRS:
        if left not in arms or right not in arms:
            continue
        stats = {}
        for m in historical.METRICS:
            common = [k for k in ids if all(m in records[s, a, k] for a in (left, right) for s in roots)]
            deltas = np.array([[records[s, left, k][m] - records[s, right, k][m]
                                for s in roots] for k in common], dtype=np.float64).mean(axis=1)
            rng = np.random.default_rng(ROOTS[0])
            idx = rng.integers(len(common), size=(historical.BOOTSTRAP_DRAWS, len(common)))
            stats[m] = dict(sources=len(common), seed_pairs=len(common) * len(roots), mean_delta=float(deltas.mean()),
                            source_cluster_95ci=np.quantile(deltas[idx].mean(1), [.025, .975]).tolist(),
                            left_wins=int((deltas < 0).sum()), ties=int((deltas == 0).sum()))
        pairs[f"{left}-{right}"] = stats
    return dict(seed_roots=list(roots), sources=len(ids), methods=methods, paired_deltas=pairs)


def verify_archived(result):
    old = ev.old.read_json(CLOSED / "seed_check/summary.json")
    for block, comparison in [(old["per_seed"][str(s)], result["per_seed"][str(s)]) for s in ROOTS] + [
            (old["all_three"], result["all_three"])]:
        for arm, legacy in ARCHIVED.items():
            for metric in historical.METRICS:
                np.testing.assert_allclose(comparison["methods"][arm]["means"][metric], block["methods"][legacy]["means"][metric],
                                           rtol=1e-12, atol=1e-12)
        for metric in historical.METRICS:
            assert comparison["paired_deltas"]["selector-baseline"][metric] == block["paired_deltas"]["new_half-baseline"][metric]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sample", "score", "check-archive"))
    parser.add_argument("--arms", choices=CONTROLS, nargs="+", default=list(CONTROLS))
    parser.add_argument("--roots", choices=ROOTS, type=int, nargs="+", default=list(ROOTS))
    args = parser.parse_args()
    rows = ev.old.read_test()
    ids = [r["clip_id"] for r in rows]
    assert len(ids) == len(set(ids)) == len({r["source_id"] for r in rows}) == 200
    assert len({shot_seed(s, k) for s in ROOTS for k in ids}) == 600
    assert ev.sha(PILOT / "data/manifest.csv") == ev.MANIFEST_SHA
    assert all(shot_seed(ROOTS[0], k) == ev.old.stable_seed(k) for k in ids)
    saved_hashes = historical.verify_weights()
    fingerprints = {arm:saved_hashes[legacy] for arm, legacy in ARCHIVED.items()}
    if args.action == "sample":
        fingerprints.update({arm:verify_half(arm) for arm in args.arms})
        model = ev.old.build_model(geometry_token_offset=0)
        assert not any(p.requires_grad for p in model.parameters())
        adapters = {a:july.load_adapter(checkpoint(a)).requires_grad_(False).eval().cuda() for a in args.arms}
        for root in args.roots:
            for arm in args.arms:
                generate(model, adapters[arm], arm, root, ids, fingerprints[arm])
        return
    arms = tuple(ARCHIVED) if args.action == "check-archive" else ARMS
    if args.action == "score":
        fingerprints.update({arm:verify_half(arm) for arm in CONTROLS})
    records = measurements(rows, arms, ROOTS, fingerprints)
    result = dict(per_seed={str(s):summarize(records, arms, [s], ids) for s in ROOTS},
                  all_three=summarize(records, arms, ROOTS, ids))
    verify_archived(result)
    if args.action == "check-archive":
        print("Re-decoded all 1200 archived baseline and selector trajectories; per-clip, aggregate and paired CIs match.")
        return
    result.update(checkpoint_sha256=fingerprints, split_sha256=ev.MANIFEST_SHA, alpha=0.5,
        draws=historical.BOOTSTRAP_DRAWS, bootstrap_seed=ROOTS[0],
        objective="J = mean position error + mean camera orientation angle in degrees / 180; failure costs 6.",
        protocol="All arms use 200 source-distinct held-out shots at three matched per-shot seeds; July decoder, top-k=10 and batch=8. No retrieval. Physical means are over valid rollouts.",
        pairing="Within-shot mean of paired seed deltas, then 4000 paired source bootstrap draws. J includes all shots. Physical paired subanalyses require all six arm/seed cells valid. Intervals refer to these fixed weights.")
    OUT.mkdir(parents=True, exist_ok=True)
    data_path = OUT / "per_clip.csv"
    with data_path.with_suffix(".tmp").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("clip_id", "source_id", "seed_root", "seed", "arm", "status", *historical.METRICS))
        writer.writeheader()
        writer.writerows(records.values())
    data_path.with_suffix(".tmp").replace(data_path)
    ev.old.save_json(OUT / "summary.json", result)
    print(json.dumps(result["all_three"]["methods"], indent=2), flush=True)


if __name__ == "__main__":
    main()
