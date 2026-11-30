"""Full motion-aligned DGCA training with a 0.5 residual at every stage."""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[4]))
from writer_lock import lock_writer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train_variant import DemonstrationTargets, pair_data, train_pair, warmup

cl = train_pair.cl
ALPHA = .5
RawAdapter = warmup.dgca.Adapter
Selector = warmup.dgca.Selector


class TrainingAdapter(RawAdapter):
    def predict(self, hidden, visual, positions):
        delta, hint = super().predict(hidden, visual, positions)
        return ALPHA * delta, hint


def load_training_adapter(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "residual_strength" in checkpoint:
        raise ValueError("Folded deployment weights cannot initialize a training adapter")
    model = TrainingAdapter(width=checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()


def warm_training(root, feedback, targets, teacher, smoke):
    captured = {}

    def make_adapter():
        captured["adapter"] = TrainingAdapter()
        return captured["adapter"]

    def make_selector():
        captured["selector"] = Selector()
        return captured["selector"]

    # The frozen researcher script constructs its networks through these two
    # factories. Substitutions are local to this call in this single process.
    with patch.object(warmup.dgca, "Adapter", make_adapter), patch.object(warmup.dgca, "Selector", make_selector):
        warmup.fit("selector", smoke_steps=warmup.dgca.META_EVERY if smoke else 0,
                   feedback_global_ids=[int(r["index"]) for r in feedback],
                   output_dir=root / "warmup", demo_targets=targets)
    models = root / "warmup/models"
    adapter, selector = models / "selector.pt", models / "selector_training_only.pt"
    if smoke:
        # The legacy smoke path returns immediately after its first meta update.
        motion = teacher.motion.cpu()
        cl.pilot.atomic_checkpoint(dict(width=128, state_dict=captured["adapter"].cpu().state_dict()), adapter)
        cl.pilot.atomic_checkpoint(dict(state_dict=captured["selector"].cpu().state_dict(),
            mean=motion.mean(0, keepdim=True), std=motion.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)),
            selector)
    return adapter, selector


def run(root, smoke):
    rows_a, rows_b, held = pair_data.partition()
    assert (len(rows_a), len(rows_b), len(held)) == (19314, 3508, 1321)
    targets = DemonstrationTargets("event")
    candidate_file = cl.ROOT / "data/train_references.npy"
    original = warmup.read_json(HERE.parent / "event/training/protocol.json")
    assert targets.signature == original["demo_targets"]
    verify = {"manifest_sha256": cl.digest(cl.ROOT / "data/manifest.csv"), "candidates_sha256": cl.digest(candidate_file),
              "backbone_sha256": cl.digest(cl.sampling.old.WEIGHTS),
              "warm_feedback_sha256": hashlib.sha256(np.array([int(r["index"]) for r in rows_b],
                                                                dtype="<i8").tobytes()).hexdigest()}
    assert all(verify[k] == original[k] for k in verify)
    reference = pair_data.baseline_costs()
    raw_refs = np.load(candidate_file, allow_pickle=False)
    sources = np.asarray([r["source_id"] for r in rows_a])
    assert raw_refs.shape == (len(rows_a), 32) and (raw_refs >= 0).all() and (raw_refs < len(rows_a)).all()
    assert not (sources[raw_refs] == sources[:, None]).any()
    refs = torch.from_numpy(raw_refs.astype(np.int64)).cuda()
    teacher = cl.Teachers(rows_a, np.array([int(r["global_index"]) for r in rows_a]))
    splits = {"A": rows_a[:16] if smoke else rows_a, "B": rows_b[:4] if smoke else rows_b}
    costs = {k: train_pair.cost_matrix(v, reference) for k, v in splits.items()}
    if not smoke:
        assert all(hashlib.sha256(v.tobytes()).hexdigest() == original["reference_cost_sha256"][k]
                   for k, v in costs.items())
    contract = dict(source_recipe="event", original_protocol_sha256=cl.digest(HERE.parent/"event/training/protocol.json"),
                    runner_sha256=cl.digest(Path(__file__)), smoke=smoke, demo_targets=targets.signature,
                    training_residual_strength=ALPHA, sampling_residual_strength=ALPHA, inference_residual_strength=ALPHA,
                    raw_checkpoints="external strength 0.5", deployment="folded once in correction head",
                    frozen_reference_draws=3, policy_draws_per_shot_per_round=1, seed=warmup.SEED,
                    warmup_steps=warmup.dgca.META_EVERY if smoke else 48290, closed_loop_rounds=2,
                    closed_loop_counts={k: len(v) for k, v in splits.items()}, **verify)
    protocol = root / "protocol.json"
    if protocol.exists() and warmup.read_json(protocol) != contract:
        raise ValueError("Existing run has a different training contract")
    cl.write_json(protocol, contract)
    signature = cl.digest(protocol)
    adapter, selector = warm_training(root, rows_b, targets, teacher, smoke)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    for rows in splits.values():
        for row in rows:
            with np.load(cl.DATA / "features" / (row["clip_id"] + ".npz")) as f:
                row["raw_visual"] = f["visual"]
    backbone = cl.sampling.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in backbone.parameters())
    out = root / "training"
    status = out / "progress.json"
    round_stats = []
    for number in (1, 2):
        folder = out / f"round{number}"
        models, report = folder / "models", folder / "training.json"
        inputs = {"adapter": cl.digest(adapter), "selector": cl.digest(selector)}
        if number == 2:
            inputs["optimizers"] = cl.digest(adapter.parent / "optimizers.pt")
        if report.exists():
            info = warmup.read_json(report)
            assert info["inputs"] == inputs and info["protocol_sha256"] == signature
            assert info["outputs"] == {name: cl.digest(models/name) for name in train_pair.MODEL_FILES}
        else:
            behavior = load_training_adapter(adapter).cuda().requires_grad_(False)
            for name, rows in splits.items():
                cl.collect_split(backbone, behavior, rows, name, folder, number, inputs["adapter"], status)
            del behavior
            banks = {name: train_pair.proposal_bank(rows, folder, name, number, inputs["adapter"], costs[name])
                     for name, rows in splits.items()}
            with patch.object(cl.pilot, "load_adapter", load_training_adapter):
                info = cl.train("selector", number, adapter, selector, teacher, banks["A"], banks["B"],
                                refs, models, status, demo_targets=targets)
            assert info["selector_updates"] == info["adapter_updates"] // 4 and info["nonzero_hypergradients"] > 0
            info.update(inputs=inputs, protocol_sha256=signature,
                        outputs={name: cl.digest(models/name) for name in train_pair.MODEL_FILES})
            cl.write_json(report, info)
        round_stats.append({k: info[k] for k in ("adapter_updates", "selector_updates", "nonzero_hypergradients")})
        adapter, selector = models / "adapter.pt", models / "selector_training_only.pt"
    half = out / "models/half.pt"
    # Both I/O calls here use the original unscaled class, outside the training-loader substitution.
    cl.finish_half(adapter, half, "selector")
    stats = dict(state="complete", smoke=smoke, protocol_sha256=signature, raw_sha256=cl.digest(adapter),
                 deployment_sha256=cl.digest(half), rounds=round_stats, residual_strength=ALPHA)
    effective, deployed = load_training_adapter(adapter).cuda(), cl.pilot.load_adapter(half).cuda()
    inside = teacher.batch(torch.arange(4))
    pos = torch.arange(300, device="cuda")
    with torch.inference_mode():
        x = effective(inside["h"], inside["visual"], pos)
        y = deployed(inside["h"], inside["visual"], pos)
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
        assert x.abs().max() > 0
        stats["reloaded_logit_max_abs_diff"] = (x-y).abs().max().item()
        if smoke:
            rows = splits["A"][:4]
            prompts = [r["movement"] for r in rows]
            seeds = [cl.sampling.seed_for(r["clip_id"], 3) for r in rows]
            visual = inside["visual"]
            seq_x = cl.sampling.rollout(backbone, prompts, seeds, "july", effective, visual)
            seq_y = cl.sampling.rollout(backbone, prompts, seeds, "july", deployed, visual)
            assert all(np.array_equal(a, b) for a, b in zip(seq_x, seq_y, strict=True))
            stats.update(warmup_steps=contract["warmup_steps"], draws_per_round=20,
                         matched_deployment_token_sequences=len(rows))
    cl.write_json(out/"complete.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    lock_path = HERE / ("smoke.lock" if smoke else "training.lock")
    with lock_path.open("a+b") as lock:
        if lock.seek(0, 2) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        lock_writer(lock.fileno())
        if smoke:
            with tempfile.TemporaryDirectory(prefix="smoke-", dir=HERE) as scratch:
                assert Path(scratch).resolve().parent == HERE
                result = run(Path(scratch), True)
            cl.write_json(HERE/"smoke.json", result)
            print(result, flush=True)
        else:
            print(run(HERE, False), flush=True)
