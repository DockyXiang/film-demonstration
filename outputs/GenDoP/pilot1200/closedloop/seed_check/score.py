"""Score three fixed July policies under matched sampling seeds, bootstrapped by source."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOSED = HERE.parent
PILOT = CLOSED.parent
sys.path.insert(0, str(CLOSED / "scripts"))
import evaluate_closedloop as ev

ROOTS = (20261123, 20261124, 20261125)
ARMS = ("baseline", "previous_half", "new_half")
PAIRS = (("new_half", "baseline"), ("new_half", "previous_half"), ("previous_half", "baseline"))
PHYSICAL = ("position_ade", "rotation_deg", "optical_axis_deg", "position_fde", "final_rotation_deg")
METRICS = ("objective_all", *PHYSICAL)
BOOTSTRAP_DRAWS = 4000


def seed_for(root, key):
    return int.from_bytes(hashlib.sha256(f"{root}/{key}".encode()).digest()[:4], "little")


def rollout_file(root, arm, key):
    if root == ROOTS[0]:
        folder = {
            "baseline": PILOT / "aligned/historical_eval/rollouts/baseline",
            "previous_half": CLOSED / "control_previous_half/rollouts/previous_half",
            "new_half": CLOSED / "evaluation_calibrated/rollouts/closedloop",
        }[arm]
    else:
        folder = HERE / str(root) / "rollouts" / arm
    return folder / (key + ".npz")


def verify_weights():
    previous = ev.old.read_json(CLOSED / "control_previous_half/summary.json")
    calibration = ev.old.read_json(CLOSED / "calibration_B/summary.json")
    hashes = dict(baseline=ev.FROZEN_SHA, previous_half=previous["previous_half_sha256"],
                  new_half=calibration["selected_sha256"])
    paths = dict(baseline=ev.old.WEIGHTS, previous_half=CLOSED / "control_previous_half/previous_half.pt",
                 new_half=CLOSED / "models/calibrated.pt")
    assert calibration["selected"] == 0.5 and calibration["split"] == "B"
    assert {arm: ev.sha(path) for arm, path in paths.items()} == hashes
    assert ev.sha(PILOT / "data/manifest.csv") == ev.MANIFEST_SHA
    return hashes


def archived_scores():
    saved = {}
    with (CLOSED / "evaluation_calibrated/per_clip.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("baseline", "closedloop"):
                arm = "new_half" if r["method"] == "closedloop" else "baseline"
                saved[arm, r["clip_id"]] = r
    with (CLOSED / "control_previous_half/per_clip.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            saved["previous_half", r["clip_id"]] = r
    assert len(saved) == 600
    return saved


def measurements(rows, roots, hashes):
    table = {}
    archive = archived_scores()
    for item in rows:
        key = item["clip_id"]
        gt = ev.old.canonical(ev.old.read_groundtruth(key), True)
        for root in roots:
            for arm in ARMS:
                with np.load(rollout_file(root, arm, key), allow_pickle=False) as d:
                    assert (str(d["checkpoint_sha256"]), str(d["protocol"]), str(d["codec"])) == (hashes[arm], "july", ev.july.CODEC)
                    seed = seed_for(root, key)
                    assert seed == int(d["seed"])
                    poses, status = ev.july.decode(d["native_ids"], "july")
                    assert status == str(d["status"])
                    record = dict(clip_id=key, source_id=item["source_id"], seed_root=root, seed=seed, arm=arm,
                                  status=status, objective_all=6.0)
                    if poses is not None:
                        np.testing.assert_array_equal(poses.astype("float32"), d["normalized_c2w"])
                        dist, angle, axis = ev.curve(gt, d["normalized_c2w"].astype("float64"))
                        record.update(position_ade=float(dist.mean()), rotation_deg=float(angle.mean()),
                                      optical_axis_deg=float(axis.mean()), position_fde=float(dist[-1]),
                                      final_rotation_deg=float(angle[-1]))
                        record["objective_all"] = record["position_ade"] + record["rotation_deg"] / 180.
                if root == ROOTS[0]:
                    ref = archive[arm, key]
                    assert record["status"] == ref["status"] and record["source_id"] == ref["source_id"]
                    for m in METRICS:
                        if m in record:
                            np.testing.assert_allclose(record[m], float(ref[m]), atol=1e-12, rtol=1e-12)
                table[root, arm, key] = record
    return table


def group(table, roots, ids):
    methods = {}
    for arm in ARMS:
        records = [table[root, arm, k] for root in roots for k in ids]
        statuses = Counter(r["status"] for r in records)
        methods[arm] = dict(attempts=len(records), valid=statuses["valid"], status_counts=dict(statuses),
                            means={m:float(np.mean([r[m] for r in records if m in r])) for m in METRICS})
    pairs = {}
    for left, right in PAIRS:
        stats = {}
        for metric in METRICS:
            # Geometry scores require both policies to have a valid pose sequence at every seed
            # included in this block. The invalid penalty keeps all sources in the primary metric J.
            common = [k for k in ids if all(metric in table[s, arm, k] for s in roots for arm in (left,right))]
            if not common:
                raise ValueError(f"No fully paired sources for {left} vs {right}, {metric}")
            group_diffs = np.array([[table[s,left,k][metric] - table[s,right,k][metric] for s in roots]
                                     for k in common], dtype=np.float64).mean(1)
            rng = np.random.default_rng(ROOTS[0])
            draws = rng.integers(len(common), size=(BOOTSTRAP_DRAWS,len(common)))
            stats[metric] = dict(sources=len(common), seed_pairs=len(common)*len(roots),
                                 mean_delta=float(group_diffs.mean()),
                                 source_cluster_95ci=np.quantile(group_diffs[draws].mean(1),[.025,.975]).tolist(),
                                 left_wins=int((group_diffs < 0).sum()), ties=int((group_diffs == 0).sum()))
        pairs[f"{left}-{right}"] = stats
    return dict(seed_roots=list(roots), sources=len(ids), methods=methods, paired_deltas=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-first", action="store_true", help="Validate first-run archived scores only without writing outputs.")
    args = parser.parse_args()
    roots = ROOTS[:1] if args.check_first else ROOTS
    hashes = verify_weights()
    rows = ev.old.read_test()
    assert len(rows) == len({r["source_id"] for r in rows}) == 200
    ids = [r["clip_id"] for r in rows]
    manifests = {}
    for root in roots[1:]:
        path = HERE / str(root) / "seeds.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            actual = [(r["clip_id"], int(r["seed"])) for r in csv.DictReader(f)]
        assert actual == [(key, seed_for(root, key)) for key in ids]
        manifests[str(root)] = ev.sha(path)
    assert len({seed_for(root,k) for root in roots for k in ids}) == len(roots) * len(ids)
    table = measurements(rows, roots, hashes)
    result = dict(frozen_hashes=hashes, split_sha256=ev.MANIFEST_SHA, new_seed_manifest_sha256=manifests,
                  per_seed={str(s):group(table,[s],ids) for s in roots},
                  objective="J = valid ADE + mean SO(3) degrees / 180; failure J = 6. Angles use first-frame aligned rotations.",
                  pairing="200 unique source clips; average seed differences within each clip, then paired source bootstrap. All attempts for J. Other metrics require all seed/policy cells in each source block to be valid. Raw per-policy physical means use available valid trials.",
                  uncertainty="Intervals reflect variation across held-out sources for the fixed training weights and listed sampling seed roots.",
                  bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=ROOTS[0])
    if args.check_first:
        print("Verified all 600 original per-clip records, including five physical metrics, J, seeds and weights.")
        return
    result["two_new"] = group(table,ROOTS[1:],ids)
    result["all_three"] = group(table,ROOTS,ids)
    path = HERE / "per_clip.csv"
    with path.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("clip_id","source_id","seed_root","seed","arm","status",*METRICS))
        writer.writeheader()
        writer.writerows(table.values())
    path.with_suffix(".tmp").replace(path)
    ev.old.save_json(HERE / "summary.json", result)
    print(json.dumps({g:result[g]["paired_deltas"]["new_half-baseline"]["objective_all"] for g in ("two_new","all_three")}))


if __name__ == "__main__":
    main()
