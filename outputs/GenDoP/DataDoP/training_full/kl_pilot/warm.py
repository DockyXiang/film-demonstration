"""Teacher-prefix training for the translation-KL pilot, using the original mix optimizer."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import warmup
import study


def row_ids(rows):
    return np.asarray([int(row["global_index"]) for row in rows], dtype=np.int64)


def positions(all_ids, selected):
    result = np.searchsorted(all_ids, selected)
    if (result >= len(all_ids)).any() or not np.array_equal(all_ids[result], selected):
        raise ValueError("A selected shot is missing from its original split.")
    return torch.from_numpy(result)


def run(arm, *, full=False):
    if arm not in ("K0", "K1", "K2"):
        raise ValueError(arm)
    if full:
        import full_study
        full_study.configure_full(study)
    target = study.ROOT / arm / "warm"
    target.mkdir(parents=True, exist_ok=True)
    dgca = warmup.dgca
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(warmup.SEED)

    a_all, train, fit, _ = study.splits()
    a_ids = row_ids(a_all)
    rows = warmup.csv_rows(warmup.SPLIT / "manifest.csv")
    b_ids = warmup.split_ids(rows, "B")
    selected_a, selected_b = row_ids(train), row_ids(fit)
    a_slots, b_slots = positions(a_ids, selected_a), positions(b_ids, selected_b)
    if (len(train), len(fit)) != ((19314, 3508) if full else (1024, 256)):
        raise ValueError("Unexpected training or feedback cohort size")
    refs_path = warmup.SPLIT / "train_references.npy"
    lineage = dict(arm=arm, seed=warmup.SEED, training_strength=0.5,
                   train_ids=hashlib.sha256(selected_a.tobytes()).hexdigest(),
                   feedback_ids=hashlib.sha256(selected_b.tobytes()).hexdigest(),
                   refs=warmup.sha(refs_path), manifest=warmup.sha(warmup.SPLIT / "manifest.csv"),
                   warm_code=warmup.sha(Path(__file__)), study_code=warmup.sha(Path(study.__file__)))
    if full:
        lineage["full_study_code"] = warmup.sha(Path(full_study.__file__))
    final_names = ("adapter.pt", "selector.pt", "optimizers.pt")
    complete = target / "complete.json"
    if complete.exists():
        saved = warmup.read_json(complete)
        valid_lineages = [lineage]
        if not full:
            # Completed pilot archives have the original scripts' fingerprints.
            valid_lineages.append(dict(lineage,
                warm_code="10cb42cadda0724ce57de3bffb37ce3555014dbaddb4b0aea595cbb8034b31a5",
                study_code="2519f37bf95167c82289a6a43df01771940e1d4fdd3acd5a788c18106b6c4b39"))
        if saved["lineage"] not in valid_lineages or saved["outputs"] != {n: warmup.sha(target/n) for n in final_names}:
            raise RuntimeError("Stored warmup differs from this experiment.")
        return saved
    if warmup.read_json(warmup.CACHE / "complete.json")["manifest_sha256"] != lineage["manifest"]:
        raise ValueError("Warmup feature cache is associated with another manifest.")

    learner, feedback = warmup.PrefixCache("A", a_ids), warmup.PrefixCache("B", b_ids)
    refs_all = np.load(refs_path, mmap_mode="r")
    if refs_all.shape != (len(a_ids), 32):
        raise ValueError("Invalid demonstration bank")
    refs = torch.from_numpy(refs_all[a_slots.numpy()].astype(np.int64)).cuda()
    a_slots_gpu = a_slots.cuda()
    motions = torch.from_numpy(np.load(warmup.RANK / "motion_phase.npy", mmap_mode="r")[a_ids])
    mean, std = motions.mean(0, keepdim=True), motions.std(0, keepdim=True, unbiased=False).clamp_min(1e-6)
    motions = ((motions - mean) / std).cuda()
    texts = torch.from_numpy(np.load(warmup.RANK / "text_unit.npy", mmap_mode="r")[a_ids]).cuda()
    images = torch.from_numpy(learner.visual).cuda()
    coeff = study.coefficients(train).cuda() if arm == "K2" else torch.full((len(train), 3), .02, device="cuda")
    adapter, selector = dgca.Adapter().cuda(), dgca.Selector().cuda()
    opt = torch.optim.SGD(adapter.parameters(), lr=dgca.ADAPTER_LR, momentum=dgca.MOMENTUM,
                          weight_decay=dgca.WEIGHT_DECAY, foreach=False)
    meta_opt = torch.optim.AdamW(selector.parameters(), lr=dgca.SELECTOR_LR)
    params, phi = tuple(adapter.parameters()), tuple(selector.parameters())
    pos = torch.arange(300, device="cuda")
    phases = pos // 100
    epoch_steps = math.ceil(len(train) / dgca.BATCH)
    feedback_steps = math.ceil(len(fit) / dgca.BATCH)
    history, previous_seconds = [], 0.
    resume = target / "resume.pt"
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["lineage"] != lineage:
            raise RuntimeError("Warmup resume does not match the active experiment.")
        adapter.load_state_dict(saved["adapter"])
        selector.load_state_dict(saved["selector"])
        opt.load_state_dict(saved["opt"])
        meta_opt.load_state_dict(saved["meta_opt"])
        history, previous_seconds = saved["history"], saved["seconds"]
    started = time.monotonic()
    b_cycle, b_order = -1, None
    for epoch in range(len(history), dgca.EPOCHS):
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(warmup.SEED + 1 + epoch))
        stats = {k: [] for k in ("ce", "hint", "weighted_kl", "kl", "feedback_ce", "selector_gradient")}
        for j, ids in enumerate(order.split(dgca.BATCH), 1):
            step = epoch * epoch_steps + j
            outer = step % dgca.META_EVERY == 0
            h, base, labels, visual = learner.batch(a_slots[ids])
            delta, hint = adapter.predict(h, visual, pos)
            delta = .5 * delta
            ce = dgca.ce(base, delta, labels)
            ix = ids.cuda()
            neighbors, queries = refs[ix], a_slots_gpu[ix]
            with torch.set_grad_enabled(outer):
                weights = selector(texts[queries], images[queries], texts[neighbors], images[neighbors], motions[neighbors])
                mixed = .75 * weights + .25 / neighbors.shape[1]
                motion_target = (mixed[..., None, None] * motions[neighbors]).sum(1)[:, phases]
            aux = F.smooth_l1_loss(hint, motion_target)
            loss = ce + dgca.AUX_WEIGHT * aux
            stats["ce"].append(ce.detach())
            stats["hint"].append(aux.detach())
            if arm != "K0":
                # Teacher caches put native row q at q+3, unlike free-running caches.
                native = base.roll(-3, dims=-1)
                mask = torch.ones_like(labels, dtype=torch.bool)
                weight_batch = coeff[ix]
                weighted = study.kl_loss(arm, native, delta, mask, weight_batch)
                with torch.no_grad():
                    if arm == "K1":
                        raw_kl = weighted.detach() / .02
                    else:
                        raw_kl = study.kl_loss("K1", native, delta.detach(), mask, torch.full_like(weight_batch, .02)) / .02
                stats["weighted_kl"].append(weighted.detach())
                stats["kl"].append(raw_kl)
                loss = loss + weighted
            opt.zero_grad(set_to_none=True)
            if outer:
                cycle, within = divmod(step // dgca.META_EVERY - 1, feedback_steps)
                if b_cycle != cycle:
                    b_cycle = cycle
                    b_order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(warmup.SEED + 10000 + cycle))
                ids_b = b_order[within * dgca.BATCH:(within + 1) * dgca.BATCH]
                hb, bb, yb, vb = feedback.batch(b_slots[ids_b])
                grads = torch.autograd.grad(loss, params, create_graph=True)
                fast = dgca.virtual_sgd(adapter, grads, opt)
                fb = dgca.ce(bb, .5 * functional_call(adapter, fast, (hb, vb, pos)), yb)
                meta_grads = torch.autograd.grad(fb, phi)
                stats["feedback_ce"].append(fb.detach())
                stats["selector_gradient"].append(torch.stack([g.detach().square().sum() for g in meta_grads]).sum().sqrt())
                meta_opt.zero_grad(set_to_none=True)
                for p, g in zip(phi, meta_grads):
                    p.grad = g.detach()
                meta_opt.step()
                for p, g in zip(params, grads):
                    p.grad = g.detach()
            else:
                loss.backward()
            if step == 1:
                first_grad_norm = torch.stack([p.grad.detach().norm() for p in params]).norm().item()
                if not math.isfinite(first_grad_norm) or first_grad_norm <= 0:
                    raise FloatingPointError("Invalid first adapter gradient")
            opt.step()
            if step == 1:
                print(f"warmup {arm} first update, adapter gradient norm {first_grad_norm:.6g}", flush=True)
            if step == 1 or j % 64 == 0 or j == epoch_steps:
                warmup.write_json(target / "progress.json", dict(arm=arm, epoch=epoch+1, stage="warmup",
                                  step=step, steps_total=epoch_steps*dgca.EPOCHS,
                                  seconds=previous_seconds+time.monotonic()-started))
        record = dict(epoch=epoch+1, step=step)
        for name, values in stats.items():
            if values:
                vals = torch.stack(values)
                if not torch.isfinite(vals).all():
                    raise FloatingPointError(f"Nonfinite {arm} warmup {name}")
                record[name] = vals.mean().item()
                if name == "selector_gradient":
                    record["nonzero_hypergradients"] = int((vals > 0).sum().item())
                    if not record["nonzero_hypergradients"]:
                        raise RuntimeError("Selector received no warmup feedback")
        history.append(record)
        seconds = previous_seconds + time.monotonic() - started
        dgca.atomic_checkpoint(dict(lineage=lineage, adapter=adapter.state_dict(), selector=selector.state_dict(),
            opt=opt.state_dict(), meta_opt=meta_opt.state_dict(), history=history, seconds=seconds), resume)
        print("warmup", arm, record, flush=True)
    seconds = previous_seconds + time.monotonic() - started
    if not all(torch.isfinite(p).all().item() for p in (*params, *phi)):
        raise FloatingPointError("Warmup produced nonfinite model parameters")
    dgca.atomic_checkpoint(dict(variant="selector", width=128, seed=warmup.SEED, training_strength=.5,
                                state_dict=adapter.cpu().state_dict(), epochs=dgca.EPOCHS), target/"adapter.pt")
    dgca.atomic_checkpoint(dict(state_dict=selector.cpu().state_dict(), mean=mean, std=std), target/"selector.pt")
    dgca.atomic_checkpoint(dict(adapter=opt.state_dict(), selector=meta_opt.state_dict()), target/"optimizers.pt")
    report = dict(lineage=lineage, epochs=dgca.EPOCHS, steps=dgca.EPOCHS*epoch_steps,
                  selector_steps=dgca.EPOCHS*epoch_steps//dgca.META_EVERY, history=history,
                  seconds=seconds, outputs={n: warmup.sha(target/n) for n in final_names})
    warmup.write_json(complete, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("K0", "K1", "K2"))
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    run(args.arm, full=args.full)
