"""Score three timing methods on paired, locally prepared camera paths."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from methods import select_demo, variants
from metrics import INVALID_COST, score


ROOT = Path(__file__).resolve().parent
GROUPS = ("mix", "rule", "demo")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(case, paths, valid):
    costs = {name: [] for name in GROUPS}
    events = {name: [] for name in GROUPS}
    timing_bias = {name: [] for name in GROUPS}
    reference = np.asarray(case["reference"])
    for path, ok in zip(paths, valid):
        if not ok:
            for name in GROUPS:
                costs[name].append(INVALID_COST)
            continue
        scores = {name: score(edited, reference, case["phase"])
                  for name, edited in variants(path, case).items()}
        for name in GROUPS:
            costs[name].append(scores[name]["cost"])
        if all(s["event_error"] is not None for s in scores.values()):
            for name in GROUPS:
                events[name].append(scores[name]["event_error"])
                timing_bias[name].append(scores[name]["signed_event_error"])

    demo = select_demo(case)
    row = {"clip_id": case["clip_id"], "phase": case["phase"], "caption": case["caption"],
           "demo_id": demo["clip_id"] if demo is not None else "",
           "demo_caption": demo["caption"] if demo is not None else "",
           "demo_rank": case["candidates"].index(demo) + 1 if demo is not None else None,
           "valid_seeds": int(sum(valid)), "event_seeds": len(events["mix"])}
    for name in GROUPS:
        row[f"{name}_cost"] = mean(costs[name])
        # Event error as a percentage of the shot duration.
        row[f"{name}_event_pct"] = 100 * mean(events[name]) if events[name] else None
        row[f"{name}_early_late_pct"] = 100 * mean(timing_bias[name]) if timing_bias[name] else None
    return row


def summarize(shots, group):
    costs = [s[f"{group}_cost"] for s in shots]
    events = [s[f"{group}_event_pct"] for s in shots if s["event_seeds"]]
    return {"group": group, "shots": len(shots), "mean_cost": mean(costs),
            "wins_vs_mix": sum(c < s["mix_cost"] for c, s in zip(costs, shots)),
            "ties_vs_mix": sum(c == s["mix_cost"] for c, s in zip(costs, shots)),
            "wins_vs_rule": sum(c < s["rule_cost"] for c, s in zip(costs, shots)),
            "mean_event_error_pct": mean(events) if events else None, "event_shots": len(events)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if not all((args.data / name).is_file() for name in ("cases.json", "mix_paths.npz")):
        parser.error(f"Place cases.json and mix_paths.npz in {args.data}, or prepare them as described in README.md.")
    cases = json.loads((args.data / "cases.json").read_text(encoding="utf-8"))["cases"]
    with np.load(args.data / "mix_paths.npz", allow_pickle=False) as cache:
        if cache["clip_ids"].tolist() != [c["clip_id"] for c in cases]:
            raise ValueError("Clip IDs in the two data files do not match.")
        if not np.array_equal(cache["seeds"], [c["seeds"] for c in cases]):
            raise ValueError("Paired seeds do not match.")
        shots = [evaluate(case, paths, valid)
                 for case, paths, valid in zip(cases, cache["poses"], cache["valid"])]
    summary = [summarize(shots, g) for g in GROUPS]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "per_shot.csv", shots)
    covered = sum(bool(s["demo_id"]) for s in shots)
    print(f"Matched demonstrations: {covered}/{len(shots)} shots")
    for s in summary:
        print(f"{s['group']:5}  mean_cost={s['mean_cost']:.5f}  "
              f"wins_vs_mix={s['wins_vs_mix']}/{len(shots)}  wins_vs_rule={s['wins_vs_rule']}/{len(shots)}")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
