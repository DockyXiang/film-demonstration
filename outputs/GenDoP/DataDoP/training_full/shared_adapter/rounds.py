"""Full-A sampled-prefix training with fixed supervision and an adapter-only optimizer."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import targets

FULL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL / "paired_win"))
sys.path.insert(0, str(FULL))
sys.path.append(str(FULL / "kl_pilot"))
import pair_data
import train_pair
from kl_pilot.rounds import SamplingAdapter, STRENGTH

cl = train_pair.cl
pilot = cl.pilot
ARMS = ("self", "uniform", "weighted")
TV_WEIGHT = 0.15
OUTPUT_FILES = ("adapter.pt", "optimizers.pt")


def set_advantages(bank, rows, reference_costs, supervision, number, fingerprint):
    n = len(rows)
    geometry_cost = np.empty(n, dtype=np.float64)
    histogram_cost = np.empty(n, dtype=np.float64)
    targets_np = supervision.detach().cpu().numpy()
    for i, (row, path) in enumerate(zip(rows, bank.paths, strict=True)):
        key = row["clip_id"]
        with np.load(path, allow_pickle=False) as data:
            if (str(data["clip_id"]) != key or str(data["checkpoint_sha256"]) != fingerprint
                    or int(data["round"]) != number or int(data["seed"]) != cl.sampling.seed_for(key, number)):
                raise ValueError(f"Behavior-policy cache mismatch at {path}")
            tokens = data["native_ids"][:int(data["length"])]
            measure = data["measure"]
        histogram = targets.generated_hist(tokens)
        if bool(measure[3]) != (histogram is not None):
            raise ValueError(f"Trajectory and histogram decode disagree at {path}")
        geometry_cost[i] = measure[0]
        histogram_cost[i] = 1.0 if histogram is None else 0.5 * np.abs(histogram - targets_np[i]).sum()
    if not np.isfinite(histogram_cost).all() or histogram_cost.min() < 0 or histogram_cost.max() > 1.000001:
        raise FloatingPointError("Invalid histogram distance on a sampled path")
    paired = train_pair.paired_advantages(geometry_cost, reference_costs)
    # Excluding the current trajectory keeps this auxiliary baseline independent of its sampled action.
    centered = histogram_cost - (histogram_cost.sum() - histogram_cost) / (n - 1)
    combined = paired + TV_WEIGHT * centered
    if not np.isfinite(combined).all():
        raise FloatingPointError("Nonfinite full-trajectory advantage")
    bank.advantages = torch.as_tensor(combined, dtype=torch.float32)
    bank.stats.update(mean_histogram_tv=float(histogram_cost.mean()), mean_geometry_advantage=float(paired.mean()),
                      mean_combined_advantage=float(combined.mean()), mean_baseline_cost=float(reference_costs.mean()),
                      histogram_advantage_sd=float(centered.std()))


def update(arm, number, adapter_path, bank, teacher, supervision, dest, progress):
    torch.manual_seed(pilot.SEED + number)
    adapter = pilot.load_adapter(adapter_path).train().cuda()
    opt = torch.optim.SGD(adapter.parameters(), lr=pilot.LR, momentum=.9, weight_decay=1e-4, foreach=False)
    if number == 2:
        saved = torch.load(adapter_path.parent / "optimizers.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(saved["adapter"])
    baseline_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    if baseline_params != 252039:
        raise ValueError("Expected only the fixed 252,039-parameter adapter to be trainable")
    pos = torch.arange(300, device="cuda")
    supervision = supervision.detach().cuda()
    order = torch.randperm(len(bank.paths), generator=torch.Generator().manual_seed(pilot.SEED + 100 * number))
    batches = order.split(cl.TRAIN_BATCH)
    stats = np.zeros(4, dtype=np.float64)
    started = time.monotonic()
    for step, ids in enumerate(batches, 1):
        sampled, truth = bank.batch(ids), teacher.batch(ids)
        delta, hint = adapter.predict(sampled["h"], sampled["visual"], pos)
        actor = pilot.actor(sampled, STRENGTH * delta)
        teacher_delta = STRENGTH * adapter(truth["h"], truth["visual"], pos)
        ce = pilot.ce(truth["logits"], teacher_delta, truth["tokens"])
        hint_tv = targets.hint_loss(hint, supervision[ids.cuda()], sampled["mask"])
        loss = pilot.ACTOR_WEIGHT * actor + pilot.TEACHER_WEIGHT * ce + pilot.HINT_WEIGHT * hint_tv
        values = torch.stack((actor, ce, hint_tv, loss)).detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite {arm} round {number} loss at update {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            norm = torch.stack([p.grad.square().sum() for p in adapter.parameters() if p.grad is not None]).sum().sqrt().item()
            if not np.isfinite(norm) or not norm > 0:
                raise FloatingPointError("Missing or invalid adapter gradient on first update")
        opt.step()
        stats += values * len(ids)
        if step == 1 or step % 128 == 0 or step == len(batches):
            cl.write_json(progress, dict(arm=arm, round=number, stage="updating", step=step, total=len(batches),
                                         seconds=time.monotonic()-started))
            print(f"{arm} round {number} update {step}/{len(batches)}", flush=True)
    if not all(torch.isfinite(p).all() for p in adapter.parameters()):
        raise FloatingPointError(f"Nonfinite {arm} round {number} parameters")
    dest.mkdir(parents=True, exist_ok=True)
    pilot.atomic_checkpoint(dict(width=128, state_dict=adapter.cpu().state_dict(), arm=arm, seed=pilot.SEED,
                                 effective_strength=STRENGTH, strength_baked=False, round=number), dest / "adapter.pt")
    pilot.atomic_checkpoint(dict(adapter=opt.state_dict()), dest / "optimizers.pt")
    losses = dict(zip(("actor", "teacher_ce", "hint_tv", "total_loss"), (stats / len(order)).tolist(), strict=True))
    return dict(adapter_updates=len(batches), selector_updates=0, trainable_parameters=baseline_params,
                first_gradient_norm=norm, mean_losses=losses, seconds=time.monotonic()-started)


def run(arm):
    rows, _, _ = pair_data.partition()
    if len(rows) != 19314 or arm not in ARMS:
        raise ValueError("Unexpected full training protocol")
    home = targets.ROOT / arm
    progress = home / "round_progress.json"
    adapter_path = home / "warm/adapter.pt"
    warm = train_pair.read_json(home / "warm/complete.json")
    if warm["outputs"]["adapter.pt"] != cl.digest(adapter_path) or warm["steps"] != 48290:
        raise ValueError("Warmup checkpoint or update count mismatch")
    supervision = targets.load_targets(arm).detach().cpu()
    if supervision.shape != (len(rows), 19):
        raise ValueError("Wrong number or dimensions of fixed target histograms")
    reference = train_pair.cost_matrix(rows, pair_data.baseline_costs())
    row_hash = hashlib.sha256("\n".join(r["clip_id"] for r in rows).encode()).hexdigest()
    backbone_hash = cl.digest(cl.sampling.old.WEIGHTS)
    if backbone_hash != "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab":
        raise ValueError("Unexpected GenDoP weights")
    common = dict(arm=arm, strength=STRENGTH, ids_sha256={"A":row_hash}, train_shots=len(rows), selector_updates=0,
                  backbone_sha256=backbone_hash, reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                  target_sha256=hashlib.sha256(supervision.numpy().tobytes()).hexdigest(), target_lineage=targets.lineage(arm),
                  code_sha256=cl.digest(Path(__file__)), targets_code_sha256=cl.digest(Path(targets.__file__)),
                  histogram_advantage_weight=TV_WEIGHT, actor_weight=pilot.ACTOR_WEIGHT, hint_weight=pilot.HINT_WEIGHT,
                  ce_weight=pilot.TEACHER_WEIGHT, batch=cl.TRAIN_BATCH, sampling_batch=cl.GEN_BATCH, seed=pilot.SEED)
    teacher = backbone = None
    for number in (1, 2):
        folder = home / f"round{number}"
        dest = folder / "models"
        report = folder / "complete.json"
        contract = dict(common, round=number, adapter_sha256=cl.digest(adapter_path),
                        optimizer_input_sha256=cl.digest(adapter_path.parent / "optimizers.pt") if number == 2 else None)
        fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        if report.exists():
            saved = train_pair.read_json(report)
            if saved["contract"] != contract or saved["outputs"] != {k:cl.digest(dest / k) for k in OUTPUT_FILES}:
                raise ValueError(f"Incompatible closed-loop outputs at {report}")
        else:
            if backbone is None:
                for row in rows:
                    with np.load(cl.DATA / "features" / (row["clip_id"] + ".npz"), allow_pickle=False) as data:
                        row["raw_visual"] = data["visual"]
                teacher = cl.Teachers(rows, np.asarray([int(r["global_index"]) for r in rows]))
                backbone = cl.sampling.old.build_model(geometry_token_offset=0)
                if any(p.requires_grad for p in backbone.parameters()):
                    raise RuntimeError("GenDoP backbone must remain frozen")
            sampler = SamplingAdapter(pilot.load_adapter(adapter_path)).eval().requires_grad_(False).cuda()
            bank = cl.collect_split(backbone, sampler, rows, "A", folder, number, fingerprint, progress)
            del sampler
            cl.write_json(progress, dict(stage="scoring_rollouts", arm=arm, round=number, shots=len(rows)))
            set_advantages(bank, rows, reference, supervision, number, fingerprint)
            summary = update(arm, number, adapter_path, bank, teacher, supervision, dest, progress)
            cl.write_json(report, dict(contract=contract, outputs={k:cl.digest(dest / k) for k in OUTPUT_FILES},
                                       A=bank.stats, sampled_trajectories=len(rows), **summary))
        adapter_path = dest / "adapter.pt"
    cl.write_json(progress, dict(stage="complete", arm=arm, rounds=2, sha256=cl.digest(adapter_path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run(parser.parse_args().arm)
