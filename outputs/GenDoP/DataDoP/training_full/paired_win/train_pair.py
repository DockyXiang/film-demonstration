"""Retrain two selector rounds with a per-shot smooth win reward and the original trajectory cost."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import closedloop as cl

WEIGHT = 0.1
TEMPERATURE = 0.1
MODEL_FILES = ("adapter.pt", "selector_training_only.pt", "optimizers.pt")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cost_matrix(rows, references):
    baseline = np.asarray([references[r["clip_id"]] for r in rows], dtype="<f8")
    if baseline.shape != (len(rows), 3) or not np.isfinite(baseline).all():
        raise ValueError("Expected three finite frozen GenDoP costs per training shot")
    return baseline


def paired_advantages(costs, baseline):
    # The three fixed reference samples are independent of this policy's action.
    # Negative tanh bonus rewards a win when minimizing the resulting cost.
    smooth_win = np.tanh((baseline - costs[:, None]) / TEMPERATURE).mean(axis=1)
    return costs - baseline.mean(axis=1) - WEIGHT * smooth_win


def proposal_bank(rows, folder, split, number, fingerprint, baseline):
    paths, measures = [], []
    for r in rows:
        key = r["clip_id"]
        path = folder / split / (key + ".npz")
        with np.load(path, allow_pickle=False) as d:
            if (str(d["clip_id"]) != key or int(d["round"]) != number
                or int(d["seed"]) != cl.sampling.seed_for(key, number)
                or str(d["checkpoint_sha256"]) != fingerprint):
                raise ValueError(f"Incompatible behavior rollout at {path}")
            measures.append(d["measure"])
        paths.append(path)
    bank = cl.SampleRows(paths, measures)
    costs = np.asarray(measures)[:, 0]
    advantage = paired_advantages(costs, baseline)
    bank.advantages = torch.as_tensor(advantage, dtype=torch.float32)
    bank.stats.update(mean_cost_advantage=float(advantage.mean()),
                      mean_baseline_cost=float(baseline.mean()),
                      win_fraction_against_reference_draws=float((costs[:, None] < baseline).mean()))
    return bank


def run(*, experiment_dir=None, demo_targets=None):
    from pair_data import baseline_costs, partition
    run_dir = HERE if experiment_dir is None else Path(experiment_dir)
    output = run_dir / "training"
    status = output / "progress.json"
    if demo_targets is not None and run_dir.resolve() == HERE.resolve():
        raise ValueError("Customized demonstration targets require a separate experiment directory")
    rows_a, rows_b, holdout = partition()
    manifest = cl.ROOT / "data/manifest.csv"
    manifest_rows = cl.read_rows(manifest)
    # The teacher cache and candidate indices both follow the original A row order.
    assert [r["clip_id"] for r in rows_a] == [r["clip_id"] for r in manifest_rows if r["split"] == "A"]
    assert {r["clip_id"] for r in rows_b + holdout} == {r["clip_id"] for r in manifest_rows if r["split"] == "B"}
    assert {r["source_id"] for r in rows_b}.isdisjoint(r["source_id"] for r in holdout)
    reference_draws = baseline_costs()
    reference = {"A": cost_matrix(rows_a, reference_draws), "B": cost_matrix(rows_b, reference_draws)}
    warm = run_dir / "warmup/models"
    adapter, selector = warm / "selector.pt", warm / "selector_training_only.pt"
    candidates = cl.ROOT / "data/train_references.npy"
    audit = read_json(cl.ROOT / "data/split_audit.json")
    split_hash = cl.digest(manifest)
    assert read_json(cl.ROOT / "cache/complete.json")["manifest_sha256"] == audit["manifest_sha256"] == split_hash
    assert audit["references_sha256"] == cl.digest(candidates)
    warm_log = read_json(run_dir / "warmup/logs/selector.json")
    if warm_log.get("demo_targets") != (demo_targets.signature if demo_targets is not None else None):
        raise ValueError("Demonstration targets differ between training stages")
    feedback_indices = np.asarray([int(r["index"]) for r in rows_b], dtype="<i8")
    feedback_hash = hashlib.sha256(feedback_indices.tobytes()).hexdigest()
    assert warm_log["feedback_sha256"] == feedback_hash and warm_log["manifest_sha256"] == split_hash
    assert warm_log["checkpoint_sha256"] == cl.digest(adapter) and warm_log["selector_sha256"] == cl.digest(selector)
    ref_log = read_json(HERE / "reference/complete.json")

    protocol = dict(version=2, seed=cl.pilot.SEED, arm="selector", manifest_sha256=split_hash,
                    candidates_sha256=cl.digest(candidates), backbone_sha256=cl.digest(cl.sampling.old.WEIGHTS),
                    warm_adapter_sha256=warm_log["checkpoint_sha256"], warm_selector_sha256=warm_log["selector_sha256"],
                    warm_feedback_sha256=feedback_hash, reference_seeds_sha256=ref_log["contract"]["seeds_sha256"],
                    reference_bank_sha256=ref_log["costs_sha256"],
                    sample_batch=cl.GEN_BATCH, train_batch=cl.TRAIN_BATCH,
                    training_residual_strength=1, inference_residual_strength=.5, soft_win_weight=WEIGHT,
                    soft_win_temperature=TEMPERATURE, reference_draws_per_shot=3,
                    cost_advantage="c - mean(b) - weight * mean(tanh((b - c) / temperature))",
                    control_variate="Each shot's mean of three independent frozen GenDoP costs",
                    cross_shot_centering=False,
                    reference_cost_sha256={s: hashlib.sha256(v.tobytes()).hexdigest() for s, v in reference.items()},
                    feedback_id_sha256=hashlib.sha256("\n".join(r["clip_id"] for r in rows_b).encode()).hexdigest(),
                    split_counts={"A":len(rows_a), "B_feedback":len(rows_b), "B_validation":len(holdout)},
                    validation_history="Source holdout excluded from paired warm training and both closed-loop rounds.",
                    optimizer="Original clipped actor, teacher CE, demonstration hint and outer feedback cadence")
    if demo_targets is not None:
        protocol["demo_targets"] = demo_targets.signature
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Training lineage mismatch in paired_win")
    cl.write_json(protocol_path, protocol)
    lineage = cl.digest(protocol_path)
    half = output / "models/half.pt"
    completion = output / "complete.json"
    if completion.is_file():
        record = read_json(completion)
        if (record["protocol_sha256"] == lineage and record["half_sha256"] == cl.digest(half)
            and record["full_sha256"] == cl.digest(output / "round2/models/adapter.pt")):
            print("Verified previously completed paired training.", flush=True)
            return
        raise ValueError("Paired training completion record does not match its models")

    raw_refs = np.load(candidates, allow_pickle=False)
    sources = np.asarray([r["source_id"] for r in rows_a])
    assert raw_refs.shape == (len(rows_a), 32) and ((raw_refs >= 0) & (raw_refs < len(rows_a))).all()
    assert not (sources[raw_refs] == sources[:, None]).any()
    refs = torch.from_numpy(raw_refs.astype(np.int64)).cuda()
    teacher = cl.Teachers(rows_a, np.asarray([int(r["global_index"]) for r in rows_a]))
    splits = {"A": rows_a, "B": rows_b}
    for rows in splits.values():
        for r in rows:
            with np.load(cl.DATA / "features" / (r["clip_id"] + ".npz"), allow_pickle=False) as d:
                r["raw_visual"] = d["visual"]
    backbone = cl.sampling.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in backbone.parameters())
    for number in (1, 2):
        folder = output / f"round{number}"
        models = folder / "models"
        report = folder / "training.json"
        inputs = {"adapter": cl.digest(adapter), "selector": cl.digest(selector)}
        if number == 2:
            inputs["optimizers"] = cl.digest(adapter.parent / "optimizers.pt")
        if report.exists():
            saved = read_json(report)
            if (saved["protocol_sha256"] != lineage or saved["inputs"] != inputs
                or saved["outputs"] != {k: cl.digest(models / k) for k in MODEL_FILES}):
                raise ValueError(f"Checkpoint does not match paired round {number}")
        else:
            sampler = cl.pilot.load_adapter(adapter).requires_grad_(False).eval().cuda()
            for split, rows in splits.items():
                cl.collect_split(backbone, sampler, rows, split, folder, number, inputs["adapter"], status)
            del sampler
            cl.write_json(status, dict(stage="loading_rollouts", round=number, split_counts=protocol["split_counts"]))
            print(f"Loading and verifying round {number} behavior rollouts", flush=True)
            banks = {s: proposal_bank(rows, folder, s, number, inputs["adapter"], reference[s])
                     for s, rows in splits.items()}
            summary = cl.train("selector", number, adapter, selector, teacher, banks["A"], banks["B"], refs, models,
                               status, demo_targets=demo_targets)
            if summary["nonzero_hypergradients"] == 0:
                raise RuntimeError("Selector had zero feedback gradient throughout this round")
            cl.write_json(report, dict(round=number, protocol_sha256=lineage, inputs=inputs,
                          outputs={k: cl.digest(models / k) for k in MODEL_FILES},
                          A=banks["A"].stats, B=banks["B"].stats, **summary))
        adapter, selector = models / "adapter.pt", models / "selector_training_only.pt"
    cl.finish_half(adapter, half, "selector")
    result = dict(state="complete", full_sha256=cl.digest(adapter), half_sha256=cl.digest(half),
                  residual_strength=.5, protocol_sha256=lineage, split_sha256=split_hash)
    cl.write_json(completion, result)
    cl.write_json(status, result)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run()
