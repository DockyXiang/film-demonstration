"""Describe how the chosen demos compare with the query shots' recorded motion."""
import csv
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1] / "pilot1200"
EXAMPLE = "1_1744/shot_0296"


def motion_error(query, references):
    error = np.abs(query - references)
    return np.where(error < 1, 0.5 * error**2, error - 0.5).mean(axis=(-1, -2))


def main():
    with (ROOT / "clip_index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "best_matches.csv").open(encoding="utf-8-sig", newline="") as f:
        best = list(csv.DictReader(f))
    ids = [r["clip_id"] for r in rows]
    assert ids == (PILOT / "data/_index/valid.txt").read_text().split()
    n = len(ids)
    assert len(best) == n == 28971
    top = np.load(ROOT / "top_ids.npy", mmap_mode="r")[:, 0].astype(int)
    raw = np.load(ROOT / "retrieval_ids.npy", mmap_mode="r")[:, 0].astype(int)
    source = np.unique([r["source_id"] for r in rows], return_inverse=True)[1]
    assert np.all(source != source[top]) and np.all(source != source[raw])
    for i, record in enumerate(best):
        assert ids[i] == record["query_id"] and ids[top[i]] == record["match_id"]

    state = torch.load(PILOT / "closedloop/models/selector_training_only.pt", weights_only=True, map_location="cpu")
    values = np.load(ROOT / "motion_phase.npy")
    assert values.shape == (n, 3, 6) and np.isfinite(values).all()
    motion = (values - state["mean"].numpy()) / state["std"].numpy()
    selected = motion_error(motion, motion[top])
    initial = motion_error(motion, motion[raw])
    rng = np.random.default_rng(20261123)
    random = []
    for _ in range(8):
        other = rng.integers(0, n, n)
        same = source == source[other]
        while same.any():
            other[same] = rng.integers(0, n, int(same.sum()))
            same = source == source[other]
        random.append(motion_error(motion, motion[other]))
    i = ids.index(EXAMPLE)
    result = {
        "shots": n, "checked_top1_csv_rows": len(best),
        "diagnostic": "Smooth L1 between standardized three-phase local translations and rotations of each query and its selected demo. Smaller values mean closer recorded motion. This check measures motion agreement only.",
        "mean_motion_distance": {"selector_top1": float(selected.mean()), "clip_top1": float(initial.mean()),
                                 "random_cross_source": float(np.mean(random))},
        "random_baseline": "Eight independent source-excluded draws per query; seed 20261123.",
        "selector_closer_than_clip_top1_count": int((selected < initial).sum()),
        "example": {"query": rows[i], "clip_top1": rows[raw[i]], "selector_top1": rows[top[i]],
                    "selector_scores": best[i]},
    }
    (ROOT / "motion_match_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(result["mean_motion_distance"])


if __name__ == "__main__":
    main()
