"""Validate the full K2 model on the historical 1,321 shots and three paired seeds."""
import gc
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
HISTORY = FULL / "dgca_followup"
OUT = HERE / "validation"
sys.path.insert(0, str(FULL))
sys.path.insert(0, str(HISTORY))
sys.path.append(str(FULL / "kl_pilot"))
import calibrate_strengths as historical
from kl_pilot import evaluate as shared

ev, val = historical.ev, historical.val


def controls():
    rows, seeds, baseline, pad = historical.data(calibration=False)
    ids = np.array([r["clip_id"] for r in rows])
    sources = np.array([r["source_id"] for r in rows])
    if pad or baseline.shape != (1321, 3) or len(set(sources)) != 103:
        raise ValueError("Historical validation cohort size changed")
    scores = val.read(HISTORY / "paper_metrics/scores_mix.json")
    mix_file = HISTORY / "validation/mix/results.npz"
    first_file = HISTORY / "paper_metrics/baseline_native.npz"
    for arm, file in (("baseline", first_file), ("mix", mix_file)):
        if ev.digest(file) != scores["generation_file_sha256"][arm]:
            raise ValueError(f"Historical {arm} archive hash mismatch")
    with np.load(mix_file, allow_pickle=False) as f:
        for k, expected in (("ids", ids), ("sources", sources), ("seeds", seeds), ("baseline", baseline)):
            np.testing.assert_array_equal(f[k], expected)
        mix = f["costs"].mean(1)
    with np.load(first_file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], ids)
        np.testing.assert_array_equal(f["seeds"], seeds[:, 0])
        np.testing.assert_array_equal(f["costs"], baseline[:, 0])
        if int(f["root"]) != val.ROOTS[0] or scores["sample_root"] != val.ROOTS[0]:
            raise ValueError("Historical first paper-scoring seed changed")
    return rows, seeds, sources, baseline, mix, first_file, mix_file


def run():
    rows, seeds, sources, baseline, mix, first_file, mix_file = controls()
    report = val.read(HERE / "K2/round2/complete.json")
    train, feedback, _ = historical.partition()
    expected_hashes = {name: hashlib.sha256("\n".join(r["clip_id"] for r in data).encode()).hexdigest()
                       for name, data in (("A", train), ("B", feedback))}
    contract = report["contract"]
    adapter = HERE / "K2/round2/models/adapter.pt"
    if (contract["arm"] != "K2" or contract["round"] != 2 or contract["strength"] != 0.5 or
            contract["ids_sha256"] != expected_hashes or ev.digest(adapter) != report["outputs"]["adapter.pt"]):
        raise ValueError("Expected completed full-data K2 raw checkpoint at strength 0.5")
    ev.weights("baseline")
    # Reuse the pilot's paired generator in this standalone process, with full-run paths.
    shared.ROOT, shared.OUT = HERE, OUT
    target = shared.collect("K2", rows)
    archive_hashes = {k: ev.digest(p) for k, p in (("K2", target), ("baseline", first_file), ("mix", mix_file))}
    signature = dict(archives=archive_hashes, adapter=ev.digest(adapter), roots=list(val.ROOTS),
                     reference_cost_sha256=val.hash_json(baseline.tolist()), tolerances=shared.TOLERANCES)
    final = OUT / "summary.json"
    if final.exists() and val.read(final)["contract"] == signature:
        print("Verified full K2 validation summary", flush=True)
        return
    with np.load(target, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["seeds"], seeds)
        np.testing.assert_array_equal(f["sources"], sources)
        np.testing.assert_array_equal(f["ids"], [r["clip_id"] for r in rows])
        cost = f["costs"].mean(1)
        errors = f["pose_errors"]
    ref = baseline.mean(1)
    gc.collect()
    torch.cuda.empty_cache()
    # The verified first-seed archive has no seed axis. Add it for the shared scorer.
    first_draw = OUT / "baseline_paper_seed.npz"
    with np.load(first_file, allow_pickle=False) as f:
        shared.cl.atomic_npz(first_draw, ids=f["ids"], native=f["native"][:, None], lengths=f["lengths"][:, None])
    paper = shared.paper_scores(rows, {"baseline": (first_draw, 0), "mix": (mix_file, 0), "K2": (target, 0)}, OUT)
    original = paper["methods"]["baseline"]
    candidate = paper["methods"]["K2"]
    tolerances = shared.TOLERANCES
    gates = {k: candidate[k] >= original[k] - tolerances[k] for k in ("f1", "coverage", "clatr_clip")}
    gates["clatr_fid"] = candidate["clatr_fid"] <= original["clatr_fid"] * (1 + tolerances["clatr_fid_relative"])
    valid = np.isfinite(errors[..., 0])
    pos, rot = errors[valid].mean(0).tolist() if valid.any() else (None, None)
    wins = int(np.sum(cost < ref))
    summary = dict(contract=signature, shots=len(rows), sources=len(set(sources)), seeds_per_shot=3,
                   shots_won=wins, ties=int(np.sum(cost == ref)), shot_win_fraction=wins/len(rows),
                   mean_cost=float(cost.mean()), baseline_mean_cost=float(ref.mean()), mix_mean_cost=float(mix.mean()),
                   historical_mix_shots_won=int((mix < ref).sum()), mean_position_ade_valid=pos,
                   mean_rotation_deg_valid=rot, invalid=int((~valid).sum()),
                   comparisons={k: shared.paired_intervals(cost, control, ref, sources)
                                for k, control in (("baseline", ref), ("historical_mix", mix))},
                   paper=paper, paper_seed_root=val.ROOTS[0], metric_tolerance_pass=gates,
                   all_four_in_tolerance=all(gates.values()), reaches_70_percent=wins / len(rows) >= .7,
                   lower_mean_error_than_gendop=bool(cost.mean() < ref.mean()))
    ev.save(final, summary)
    print(f"K2 {wins}/{len(rows)} wins, mean cost {cost.mean():.6f} vs GenDoP {ref.mean():.6f}, four {gates}", flush=True)


if __name__ == "__main__":
    run()
