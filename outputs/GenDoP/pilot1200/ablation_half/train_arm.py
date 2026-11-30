"""Continue each frozen-backbone control with its own sampled prefixes."""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from sample_arm import ROOT, initial_checkpoint
import train_closedloop as closed
from calibrate_strength import scaled_adapter, check_scaling


def fit(arm, round_number):
    torch.manual_seed(closed.SEED + round_number)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    initial = initial_checkpoint(arm, round_number)
    source_hash = closed.file_hash(initial)
    destination = ROOT / arm
    groups = closed.get_groups()
    bank = closed.Bank(groups["A"], closed.ALIGNED / "features")
    # SampledBank's directory is per-arm. The original A/B manifest and
    # start-aligned references remain shared with the existing selector arm.
    closed.ROOT = destination
    sampled = closed.SampledBank(groups["A"], round_number, "A", source_hash)
    feedback_stats = closed.SampledBank(groups["B"], round_number, "B", source_hash).stats
    adapter = closed.load_adapter(initial).train().cuda()
    optimizer = torch.optim.SGD(adapter.parameters(), lr=closed.LR, momentum=0.9,
                                weight_decay=1e-4, foreach=False)
    if round_number == 2:
        state = torch.load(initial.parent / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state)
    pos = torch.arange(300, device="cuda")
    if arm == "uniform":
        candidate_ids = closed.reference_ids(groups["A"])
        motion = bank.data["motion"]
        standard = (motion - motion.mean(0, keepdim=True)) / motion.std(
            0, unbiased=False, keepdim=True).clamp_min(1e-6)
        # Average the same eight candidates as the selector arm, independently
        # for each query and each of the three six-component motion phases.
        avg_motion = standard.cuda()[candidate_ids].mean(dim=1)

    rng = torch.Generator().manual_seed(closed.SEED + 100 * round_number)
    batches = torch.randperm(len(groups["A"]), generator=rng).split(closed.ROUND_BATCH)
    records = []
    started = time.perf_counter()
    for step, ids in enumerate(batches, 1):
        sampled_batch = sampled.batch(ids)
        true_batch = bank.learner_batch(ids, "cuda")
        assert torch.allclose(F.normalize(sampled_batch["visual"], dim=-1), true_batch["visual"], atol=3e-5)
        delta, hints = adapter.predict(sampled_batch["h"], sampled_batch["visual"], pos)
        policy_loss = closed.actor(sampled_batch, delta)
        true_delta = adapter(true_batch["h"], true_batch["visual"], pos)
        teacher_loss = closed.ce(true_batch["logits"], true_delta, true_batch["tokens"])
        loss = closed.ACTOR_WEIGHT * policy_loss + closed.TEACHER_WEIGHT * teacher_loss
        record = {"step": step, "actor": policy_loss.item(), "anchor_ce": teacher_loss.item()}
        if arm == "uniform":
            target = avg_motion[ids.cuda()][:, pos // 100, :]
            error = F.smooth_l1_loss(hints, target, reduction="none").mean(dim=-1)
            mask = sampled_batch["mask"]
            hint_loss = (error * mask).sum() / mask.sum()
            loss = loss + closed.HINT_WEIGHT * hint_loss
            record["auxiliary"] = hint_loss.item()
        if not np.isfinite(list(record.values())).all():
            raise FloatingPointError(record)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        records.append(record)

    assert len(records) == 200 and all(torch.isfinite(p).all() for p in adapter.parameters())
    full_folder = destination / f"round{round_number}/models"
    full_folder.mkdir(exist_ok=True)
    full_path = full_folder / "adapter.pt"
    adapter = adapter.cpu()
    closed.atomic_checkpoint(dict(width=128, state_dict=adapter.state_dict(), variant=arm,
                                  round=round_number, seed=closed.SEED), full_path)
    closed.atomic_checkpoint(optimizer.state_dict(), full_folder / "optimizer.pt")
    full_hash = closed.file_hash(full_path)
    summary = dict(arm=arm, round=round_number, behavior_sha256=source_hash,
                   output_sha256=full_hash, split_sha256=closed.SPLIT_SHA,
                   candidates_sha256=closed.REFS_SHA if arm == "uniform" else None,
                   alpha_during_generation=1, adapter_updates=200, selector_updates=0,
                   train_batch=closed.ROUND_BATCH, b_used_for_updates=False,
                   seconds=time.perf_counter()-started, rollout={"A": sampled.stats, "B": feedback_stats},
                   updates=records)
    if round_number == 2:
        output = destination / "models/half.pt"
        output.parent.mkdir(exist_ok=True)
        half = scaled_adapter(adapter, 0.5)
        closed.atomic_checkpoint(dict(width=128, state_dict=half.state_dict(), variant=arm,
                                      seed=closed.SEED, residual_strength=0.5,
                                      source_sha256=full_hash), output)
        check_scaling(adapter, closed.load_adapter(output), 0.5)
        summary["half_sha256"] = closed.file_hash(output)
    summary_file = full_folder.parent / "training.json"
    temporary = summary_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(summary_file)
    print(arm, round_number, summary["seconds"], summary["rollout"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["plain", "uniform"])
    parser.add_argument("--round", type=int, required=True, choices=[1, 2])
    args = parser.parse_args()
    fit(args.arm, args.round)
