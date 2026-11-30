"""Compare frozen-selector adapter arms on the historical paired validation cohort."""
import argparse
import csv
import gc
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
FULL = ROOT.parent
OUT = ROOT / "validation"
ARMS = ("self", "uniform", "weighted")
sys.path.insert(0, str(FULL))
from kl_full.evaluate_full_k2 import controls, ev, historical, shared, val


def confirm_adapter(arm):
    train, _, _ = historical.partition()
    train_hash = hashlib.sha256("\n".join(row["clip_id"] for row in train).encode()).hexdigest()
    if len(train) != 19314:
        raise ValueError("Unexpected full A membership")
    saved = val.read(ROOT / arm / "round2/complete.json")
    contract = saved["contract"]
    adapter_hash = ev.digest(ROOT / arm / "round2/models/adapter.pt")
    if (contract["arm"] != arm or contract["round"] != 2 or contract["strength"] != .5
            or contract["ids_sha256"]["A"] != train_hash or saved["outputs"]["adapter.pt"] != adapter_hash):
        raise ValueError(f"{arm} full A checkpoint did not pass validation")
    return adapter_hash


def summarize_geometry(cost, reference):
    wins = int((cost < reference).sum())
    return dict(shots_won=wins, ties=int((cost == reference).sum()), losses=int((cost > reference).sum()),
                shot_win_fraction=wins / len(cost), mean_cost=float(cost.mean()),
                lower_mean_than_original=bool(cost.mean() < reference.mean()),
                hits_70_percent=wins >= .7 * len(cost))


def threshold_pass(scores, baseline):
    tolerances = shared.TOLERANCES
    passed = {k: scores[k] >= baseline[k] - tolerances[k] for k in ("f1", "coverage", "clatr_clip")}
    passed["clatr_fid"] = scores["clatr_fid"] <= baseline["clatr_fid"] * (1 + tolerances["clatr_fid_relative"])
    return passed


def read_rollout(path, ids, sources, seeds):
    with np.load(path, allow_pickle=False) as f:
        for name, expected in (("ids", ids), ("sources", sources), ("seeds", seeds)):
            np.testing.assert_array_equal(f[name], expected)
        cost, errors = f["costs"], f["pose_errors"]
    if cost.shape != (1321, 3) or errors.shape != (1321, 3, 2) or not np.isfinite(cost).all():
        raise ValueError(f"Invalid free generation archive {path}")
    valid = np.isfinite(errors).all(-1)
    pos, rot = errors[valid].mean(0).tolist() if valid.any() else (None, None)
    return cost.mean(1), dict(invalid=int((~valid).sum()), mean_position_ade_valid=pos, mean_rotation_deg_valid=rot)


def paper_inputs(baseline_file, mix_file, arms):
    # The archived original-native file contains the historic first seed with no draw axis.
    converted = OUT / "baseline_paper_seed.npz"
    with np.load(baseline_file, allow_pickle=False) as f:
        shared.cl.atomic_npz(converted, ids=f["ids"], native=f["native"][:, None], lengths=f["lengths"][:, None])
    return {"baseline": (converted, 0), "mix": (mix_file, 0),
            **{arm: (OUT / arm / "rollouts.npz", 0) for arm in arms}}


def evaluate(arms):
    rows, seeds, sources, baseline, mix, first_file, mix_file = controls()
    shared.ROOT, shared.OUT = ROOT, OUT
    ev.weights("baseline")
    ids = np.array([r["clip_id"] for r in rows])
    ref = baseline.mean(axis=1)
    cost = {"baseline": ref, "mix": mix}
    extra, archives, checkpoints = {}, {}, {}
    for arm in arms:
        checkpoints[arm] = confirm_adapter(arm)
        target = shared.collect(arm, rows)
        archives[arm] = ev.digest(target)
        cost[arm], extra[arm] = read_rollout(target, ids, sources, seeds)

    archive_contract = dict(rollouts=archives, adapters=checkpoints, roots=list(val.ROOTS),
                            baseline_sha256=ev.digest(first_file), mix_sha256=ev.digest(mix_file),
                            reference_cost_sha256=val.hash_json(baseline.tolist()), tolerances=shared.TOLERANCES,
                            experiment_evaluation_code_sha256=ev.digest(Path(__file__)))
    is_combined = len(arms) == len(ARMS)
    folder = OUT if is_combined else OUT / arms[0]
    path = folder / "summary.json"
    if path.exists() and val.read(path)["contract"] == archive_contract and (folder / "per_shot.csv").is_file():
        print("Verified", path, flush=True)
        return

    paper = None
    if is_combined:
        # If support and RNG are identical, use the previously scored official metrics directly.
        prior = {}
        for arm in arms:
            result = OUT / arm / "summary.json"
            if result.exists():
                record = val.read(result)
                expected_contract = dict(archive_contract, rollouts={arm: archives[arm]}, adapters={arm: checkpoints[arm]})
                if record["contract"] == expected_contract:
                    prior[arm] = record["paper"]
        if set(prior) == set(arms):
            p0 = prior[arms[0]]
            if (len(p0["shot_ids"]) == len(rows)
                    and all(p["shot_ids"] == p0["shot_ids"] and p["evaluator_sha256"] == p0["evaluator_sha256"]
                            and p["evaluator_seed"] == p0["evaluator_seed"] and
                            all(p["methods"][label] == p0["methods"][label] for label in ("baseline", "mix"))
                            for p in prior.values())):
                paper = dict(p0, methods=dict(p0["methods"]), fallback_counts=dict(p0["fallback_counts"]))
                for arm, p in prior.items():
                    paper["methods"][arm] = p["methods"][arm]
                    paper["fallback_counts"][arm] = p["fallback_counts"][arm]
    if paper is None:
        gc.collect()
        torch.cuda.empty_cache()
        paper = shared.paper_scores(rows, paper_inputs(first_file, mix_file, arms), folder)

    geometric = {name: summarize_geometry(x, ref) for name, x in cost.items() if name != "baseline"}
    geometric["baseline"] = dict(mean_cost=float(ref.mean()))
    for arm in arms:
        geometric[arm].update(extra[arm])
    comparisons = {}
    for arm in arms:
        comparisons[arm] = {}
        for other, paired in cost.items():
            if arm != other:
                item = shared.paired_intervals(cost[arm], paired, ref, sources)
                item.update(head_to_head_wins=int((cost[arm] < paired).sum()),
                            head_to_head_ties=int((cost[arm] == paired).sum()))
                comparisons[arm][other] = item

    per_shot = folder / "per_shot.csv"
    temp = per_shot.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["clip_id", "source_id", *(name + "_mean_cost" for name in cost)])
        for i in range(len(rows)):
            writer.writerow([ids[i], sources[i], *(float(values[i]) for values in cost.values())])
    temp.replace(per_shot)
    passed = {arm: threshold_pass(paper["methods"][arm], paper["methods"]["baseline"]) for arm in (*arms, "mix")}
    ev.save(path, dict(contract=archive_contract, shots=len(rows), sources=len(set(sources)), seeds_per_shot=3,
                       historical_mix_training_strength=1.0, historical_mix_inference_strength=.5,
                       arm_strength=.5, geometric=geometric, comparisons=comparisons, paper_seed_root=val.ROOTS[0],
                       paper_common_shots=len(paper["shot_ids"]), paper=paper, tolerance_pass=passed,
                       per_shot_sha256=ev.digest(per_shot)))
    print("Geometry", geometric, "paper", paper["methods"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "compare"))
    choice = parser.parse_args().arm
    evaluate(ARMS if choice == "compare" else (choice,))
