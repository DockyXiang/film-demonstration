"""Two sampled-prefix rounds of the 0.5-strength mix/KL pilot."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

import study

FULL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL / "paired_win"))
import pair_data
import train_pair

cl = train_pair.cl
pilot = cl.pilot
STRENGTH = 0.5
MODEL_FILES = ("adapter.pt", "selector_training_only.pt", "optimizers.pt")


class SamplingAdapter(nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.raw = raw

    def forward(self, h, visual, positions):
        return STRENGTH * self.raw(h, visual, positions)


def phase_counts(paths):
    slots = np.arange(300)
    translation = np.isin(slots % 10, (4, 5, 6))
    counts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as sample:
            valid = translation & (slots < int(sample["length"]))
        counts.append(valid.reshape(3, 100).sum(axis=1))
    return np.asarray(counts)


def update(arm, number, initial, dest, teacher, full_positions, refs, a, b, coeff, progress):
    torch.manual_seed(pilot.SEED + number)
    adapter = pilot.load_adapter(initial["adapter"]).train().cuda()
    selection = torch.load(initial["selector"], map_location="cpu", weights_only=True)
    selector = pilot.Selector().cuda().train()
    selector.load_state_dict(selection["state_dict"])
    opt = torch.optim.SGD(adapter.parameters(), lr=pilot.LR, momentum=0.9, weight_decay=1e-4, foreach=False)
    meta_opt = torch.optim.AdamW(selector.parameters(), lr=pilot.SELECTOR_LR)
    # The original mix recipe starts a fresh optimizer at the sampled-prefix transition.
    if number == 2:
        state = torch.load(initial["optimizers"], map_location="cpu", weights_only=True)
        opt.load_state_dict(state["adapter"])
        meta_opt.load_state_dict(state["selector"])

    mean, std = selection["mean"].cuda(), selection["std"].cuda()
    motion = (teacher.motion - mean) / std
    coeff = coeff.to("cuda")
    pos = torch.arange(300, device="cuda")
    phase = pos // 100
    theta, phi = tuple(adapter.parameters()), tuple(selector.parameters())
    seed = pilot.SEED + 100 * number
    batches = torch.randperm(len(a.paths), generator=torch.Generator().manual_seed(seed)).split(cl.TRAIN_BATCH)
    outer_batches = cl.permutations(len(b.paths), seed + 1)
    records = []
    start = time.perf_counter()
    for step, ids in enumerate(batches, 1):
        outer = step % 4 == 0
        sampled = a.batch(ids)
        full_ids = full_positions[ids]
        truth = teacher.batch(full_ids)
        delta, hint = adapter.predict(sampled["h"], sampled["visual"], pos)
        delta = delta * STRENGTH
        actor = pilot.actor(sampled, delta)
        teacher_delta = STRENGTH * adapter(truth["h"], truth["visual"], pos)
        teacher_ce = pilot.ce(truth["logits"], teacher_delta, truth["tokens"])
        ix = full_ids.cuda()
        neighbors = refs[ix]
        with torch.set_grad_enabled(outer):
            weights = selector(teacher.text[ix], teacher.image[ix], teacher.text[neighbors],
                               teacher.image[neighbors], motion[neighbors])
            mixed = 0.75 * weights + 0.25 / neighbors.shape[1]
            target = (mixed[..., None, None] * motion[neighbors]).sum(1)[:, phase, :]
        mask = sampled["mask"]
        hint_error = F.smooth_l1_loss(hint, target, reduction="none").mean(-1)
        hint_loss = (hint_error * mask).sum() / mask.sum()
        factors = coeff[ids.cuda()]
        kl = study.kl_loss(arm, sampled["logits"], delta, mask, factors)
        with torch.no_grad():
            raw_kl = (kl.detach() if arm == "K1" else
                      study.kl_loss("K1", sampled["logits"], delta.detach(), mask,
                                    torch.full_like(factors, study.LAMBDA))) / study.LAMBDA
        loss = pilot.ACTOR_WEIGHT * actor + pilot.TEACHER_WEIGHT * teacher_ce + pilot.HINT_WEIGHT * hint_loss + kl
        record = dict(step=step, actor=actor.item(), anchor_ce=teacher_ce.item(),
                      auxiliary=hint_loss.item(), kl_weighted=kl.item(), kl_unweighted=raw_kl.item())
        opt.zero_grad(set_to_none=True)
        if outer:
            grads = torch.autograd.grad(loss, theta, create_graph=True)
            fast = pilot.virtual_sgd(adapter, grads, opt)
            feedback = b.batch(next(outer_batches))
            scores = STRENGTH * functional_call(adapter, fast, (feedback["h"], feedback["visual"], pos))
            objective = pilot.actor(feedback, scores)
            meta_grads = torch.autograd.grad(objective, phi)
            norm = torch.stack([g.detach().square().sum() for g in meta_grads]).sum().sqrt()
            record.update(outer_actor=objective.item(), selector_gradient=norm.item())
            meta_opt.zero_grad(set_to_none=True)
            for param, grad in zip(phi, meta_grads, strict=True):
                param.grad = grad.detach()
            meta_opt.step()
            for param, grad in zip(theta, grads, strict=True):
                param.grad = grad.detach()
        else:
            loss.backward()
        if not np.isfinite(list(record.values())).all():
            raise FloatingPointError(f"{arm} round {number} invalid update {record}")
        opt.step()
        records.append(record)
        if step == 1 or step % 32 == 0 or step == len(batches):
            cl.write_json(progress, dict(arm=arm, stage="updating", round=number, step=step,
                                         total=len(batches), seconds=time.perf_counter() - start))
            print(f"{arm} round {number} update {step}/{len(batches)}", flush=True)

    norms = [r["selector_gradient"] for r in records if "selector_gradient" in r]
    if len(norms) != len(batches) // 4 or not any(value > 0 for value in norms):
        raise RuntimeError("Missing B-feedback gradients on the selector")
    if not all(torch.isfinite(p).all() for p in (*theta, *phi)):
        raise FloatingPointError(f"{arm} round {number} parameters became nonfinite")
    dest.mkdir(parents=True, exist_ok=True)
    pilot.atomic_checkpoint(dict(width=128, state_dict=adapter.cpu().state_dict(), variant=arm,
                                 effective_strength=STRENGTH, strength_baked=False, round=number, seed=pilot.SEED),
                            dest / "adapter.pt")
    pilot.atomic_checkpoint(dict(state_dict=selector.cpu().state_dict(), mean=mean.cpu(), std=std.cpu()),
                            dest / "selector_training_only.pt")
    pilot.atomic_checkpoint(dict(adapter=opt.state_dict(), selector=meta_opt.state_dict()), dest / "optimizers.pt")
    return dict(adapter_updates=len(records), selector_updates=len(norms), nonzero_hypergradients=sum(v > 0 for v in norms),
                records=records, seconds=time.perf_counter() - start)


def run(arm):
    if arm not in ("K0", "K1", "K2"):
        raise ValueError(arm)
    home = study.ROOT / arm
    all_a, train, feedback, _ = study.splits()
    positions = {r["clip_id"]: i for i, r in enumerate(all_a)}
    full_ids = torch.tensor([positions[r["clip_id"]] for r in train])
    sources = np.asarray([r["source_id"] for r in all_a])
    raw_refs = np.load(FULL / "data/train_references.npy", allow_pickle=False)
    if raw_refs.shape != (len(all_a), 32) or (sources[raw_refs] == sources[:, None]).any():
        raise ValueError("Expected cross-source A-only ranked references")
    references = pair_data.baseline_costs()
    groups = {"A": train, "B": feedback}
    control = {s: train_pair.cost_matrix(rows, references) for s, rows in groups.items()}
    position_hash = {s: hashlib.sha256("\n".join(r["clip_id"] for r in rows).encode()).hexdigest()
                     for s, rows in groups.items()}
    for rows in groups.values():
        for row in rows:
            with np.load(cl.DATA / "features" / (row["clip_id"] + ".npz"), allow_pickle=False) as features:
                row["raw_visual"] = features["visual"]
    initial = {"adapter": home / "warm/adapter.pt", "selector": home / "warm/selector.pt"}
    teacher = backbone = refs = None
    progress = home / "round_progress.json"
    for number in (1, 2):
        folder = home / f"round{number}"
        dest = folder / "models"
        report = folder / "complete.json"
        inputs = {k: cl.digest(p) for k, p in initial.items()}
        contract = dict(arm=arm, round=number, inputs=inputs, ids_sha256=position_hash, strength=STRENGTH,
                        source_sha256=cl.digest(Path(__file__)), kl_sha256=cl.digest(Path(study.__file__)))
        fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        if report.is_file():
            saved = json.loads(report.read_text(encoding="utf-8"))
            if saved["contract"] != contract or saved["outputs"] != {k: cl.digest(dest / k) for k in MODEL_FILES}:
                raise ValueError(f"Incompatible closed-loop checkpoint at {report}")
        else:
            if teacher is None:
                teacher = cl.Teachers(all_a, np.asarray([int(r["global_index"]) for r in all_a]))
                refs = torch.from_numpy(raw_refs.astype(np.int64)).cuda()
                backbone = cl.sampling.old.build_model(geometry_token_offset=0)
                if any(p.requires_grad for p in backbone.parameters()):
                    raise RuntimeError("Frozen GenDoP has trainable parameters")
            sampler = SamplingAdapter(pilot.load_adapter(initial["adapter"])).eval().requires_grad_(False).cuda()
            for split, rows in groups.items():
                cl.collect_split(backbone, sampler, rows, split, folder, number, fingerprint, progress)
            del sampler
            banks = {s: train_pair.proposal_bank(rows, folder, s, number, fingerprint, control[s])
                     for s, rows in groups.items()}
            counts = phase_counts(banks["A"].paths)
            if arm == "K2":
                coeff = study.coefficients(train, counts=counts)
            else:
                coeff = torch.full((len(train), 3), study.LAMBDA if arm == "K1" else 0.)
            summary = update(arm, number, initial, dest, teacher, full_ids, refs, banks["A"], banks["B"], coeff, progress)
            weight_stats = dict(min=coeff.min().item(), max=coeff.max().item(),
                                phase_mean=np.average(coeff.numpy(), weights=counts, axis=0).tolist())
            cl.write_json(report, dict(contract=contract, outputs={k: cl.digest(dest / k) for k in MODEL_FILES},
                                       A=banks["A"].stats, B=banks["B"].stats, kl_weights=weight_stats, **summary))
        initial = {"adapter": dest / "adapter.pt", "selector": dest / "selector_training_only.pt",
                   "optimizers": dest / "optimizers.pt"}
    cl.write_json(progress, dict(stage="complete", arm=arm, rounds=2, effective_strength=STRENGTH,
                                 raw_checkpoint=str(initial["adapter"]), sha256=cl.digest(initial["adapter"])))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("K0", "K1", "K2"))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run(parser.parse_args().arm)
