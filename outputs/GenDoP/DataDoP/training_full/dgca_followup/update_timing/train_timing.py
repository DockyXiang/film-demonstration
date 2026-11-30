"""Matched teacher-prefix and on-policy updates for the two timing schedules."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "phase_from_start"))
import train_from_start as shared

cal, dgca, pilot, warmup = shared.cal, shared.dgca, shared.pilot, shared.warmup
ALPHA = 0.5
BATCH = 4
STEPS_PER_BLOCK = 64
INTERLEAVE_AFTER = (128, 448, 832, 1152, 1536, 1856, 2240, 2560)
SEED = warmup.SEED


class EffectiveAdapter(dgca.Adapter):
    """Keep raw parameters in the checkpoint and scale the residual once in forward."""

    def predict(self, h, visual, pos):
        raw, hint = super().predict(h, visual, pos)
        return ALPHA * raw, hint


def schedule(arm):
    teacher = [("teacher", index) for index in range(40)]
    generated = [("generated", index) for index in range(8)]
    if arm == "tail":
        return teacher + generated
    order = []
    for item in teacher:
        order.append(item)
        count = (item[1] + 1) * STEPS_PER_BLOCK
        if count in INTERLEAVE_AFTER:
            order.append(generated[INTERLEAVE_AFTER.index(count)])
    return order


def permutation(size, seed):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed))


def orders():
    # For each update type both arms consume the same sequence, regardless of wall-clock order.
    a_teacher = torch.cat([permutation(1024, SEED + 1 + e) for e in range(10)])
    b_teacher = torch.cat([permutation(256, SEED + 10000 + e) for e in range(8)])
    a_generated = torch.cat([permutation(1024, SEED + 20000 + e) for e in range(2)])
    # A block has at most 52 meta rows and contains no duplicate during the cycle wrap.
    b_generated = permutation(256, SEED + 30000).repeat(2)[:(512 // 5) * BATCH]
    return {"teacher": (a_teacher, b_teacher), "generated": (a_generated, b_generated)}


def order_proof(order, cohort):
    def hash_values(values):
        return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
    result = {}
    for mode, lists in order.items():
        for split, indices in zip(("A", "B_meta"), lists, strict=True):
            ids = [cohort[split][i] for i in indices.tolist()]
            result[f"{mode}_{split}"] = dict(
                shots=len(ids), batches=len(ids) // BATCH, shot_order_sha256=hash_values(ids))
            if mode == "generated":
                triples = [[cal.refs.reference_seed(k, draw) for draw in range(3)] for k in ids]
                result[f"{mode}_{split}"]["seed_triples_sha256"] = hash_values(triples)
    return result


def actor(batch, effective_delta):
    length = batch["mask"].sum(dim=1)
    assert (length > 0).all()
    return pilot.actor(dict(batch, adv=batch["adv"] * (300 / length)), effective_delta)


def fit_block(data, learner, mode, block, order, samples):
    adapter, selector, opt, meta_opt = learner
    opt.param_groups[0]["lr"] = dgca.ADAPTER_LR if mode == "teacher" else pilot.LR
    meta_opt.param_groups[0]["lr"] = dgca.SELECTOR_LR if mode == "teacher" else pilot.SELECTOR_LR
    a_order, b_order = order[mode]
    loss_values, hypernorms = [], []
    start = block * STEPS_PER_BLOCK
    adapter.train()
    for step in range(start + 1, start + STEPS_PER_BLOCK + 1):
        sl = slice((step - 1) * BATCH, step * BATCH)
        ids = a_order[sl]
        outer = step % dgca.META_EVERY == 0
        h, base, label, visual = data.batch("A", ids)
        delta, true_hint = adapter.predict(h, visual, data.pos)
        ce = dgca.ce(base, delta, label)
        target, _ = data.target_for(selector, ids, outer)
        if mode == "teacher":
            loss = ce + dgca.AUX_WEIGHT * F.smooth_l1_loss(true_hint, target)
        else:
            sample = samples["A"].batch(ids)
            delta, hint = adapter.predict(sample["h"], sample["visual"], data.pos)
            error = F.smooth_l1_loss(hint, target.repeat_interleave(3, dim=0), reduction="none").mean(-1)
            mask = sample["mask"]
            hint_loss = ((error * mask).sum(-1) / mask.sum(-1)).mean()
            loss = pilot.ACTOR_WEIGHT * actor(sample, delta) + pilot.TEACHER_WEIGHT * ce + pilot.HINT_WEIGHT * hint_loss
        feedback = None
        if outer:
            nth = step // dgca.META_EVERY - 1
            b_ids = b_order[nth * BATCH:(nth + 1) * BATCH]
            if mode == "teacher":
                bh, bb, bl, bv = data.batch("B", b_ids)
                def feedback(fast):
                    return dgca.ce(bb, functional_call(adapter, fast, (bh, bv, data.pos)), bl)
            else:
                b_sample = samples["B"].batch(b_ids)
                def feedback(fast):
                    d = functional_call(adapter, fast, (b_sample["h"], b_sample["visual"], data.pos))
                    return actor(b_sample, d)
        hyper = shared.update(adapter, selector, opt, meta_opt, loss, feedback)
        loss_values.append(loss.detach().item())
        if hyper is not None:
            hypernorms.append(hyper)
    if not np.isfinite(loss_values).all() or not np.isfinite(hypernorms).all():
        raise FloatingPointError(f"Non-finite {mode} objective or hypergradient at block {block}")
    return dict(mode=mode, block=block, a_updates=len(loss_values), b_updates=len(hypernorms),
                nonzero_outer=sum(x > 0 for x in hypernorms), mean_loss=float(np.mean(loss_values)))


def train(arm):
    import collect_timing
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    adapter = EffectiveAdapter().cuda()
    selector = dgca.Selector().cuda()
    opt = torch.optim.SGD(adapter.parameters(), lr=dgca.ADAPTER_LR, momentum=dgca.MOMENTUM,
                          weight_decay=dgca.WEIGHT_DECAY, foreach=False)
    meta_opt = torch.optim.AdamW(selector.parameters(), lr=dgca.SELECTOR_LR)
    learner = adapter, selector, opt, meta_opt
    dest = OUT / arm
    dest.mkdir(exist_ok=True)
    data = shared.TrainingData()
    order = orders()
    proof = order_proof(order, cal.read(shared.COHORT))
    schedule_table = {name: schedule(name) for name in ("tail", "interleaved")}
    initial = dict(initial_adapter_sha256=shared.weight_digest(adapter),
                   initial_selector_sha256=shared.weight_digest(selector))
    with torch.no_grad():
        h, _, _, vis = data.batch("A", slice(0, 4))
        assert torch.count_nonzero(adapter(h, vis, data.pos)).item() == 0
    spec = dict(alpha=ALPHA, source="random initialization; old fixed-phase event DGCA",
                seed=SEED, cohort_sha256=warmup.sha(shared.COHORT), demo=data.signature,
                schedule=schedule_table, order=proof, meta_every=dgca.META_EVERY,
                collector_sha256=warmup.sha(Path(collect_timing.__file__)), trainer_sha256=warmup.sha(Path(__file__)),
                teacher_learning_rates=[dgca.ADAPTER_LR, dgca.SELECTOR_LR],
                generated_learning_rates=[pilot.LR, pilot.SELECTOR_LR],
                feedback="shared three-seed shot advantage; equal valid-token-normalized draws", **initial)
    canonical = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    signature = hashlib.sha256(canonical.encode()).hexdigest()
    protocol = dest / "protocol.json"
    if protocol.exists() and json.loads(canonical) != cal.read(protocol):
        raise ValueError("Training protocol changed since the first run")
    warmup.write_json(protocol, spec)
    checkpoint, done = dest / "resume.pt", dest / "training.json"
    if done.exists():
        previous = cal.read(done)
        assert previous["protocol_sha256"] == signature and previous["adapter_sha256"] == warmup.sha(dest / "adapter.pt")
        return
    events = schedule_table[arm]
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["protocol"] == signature and state["arm"] == arm
        for component, key in zip(learner, ("adapter", "selector", "opt", "meta_opt"), strict=True):
            component.load_state_dict(state[key])
        history = state["history"]
        assert [(r["mode"], r["block"]) for r in history] == events[:len(history)]
        del state
    backbone = None
    for mode, block in events[len(history):]:
        start = time.monotonic()
        samples = None
        if mode == "generated":
            if backbone is None:
                backbone = cal.ev.july.old.build_model(geometry_token_offset=0)
                assert all(not p.requires_grad for p in backbone.parameters())
            begin = block * STEPS_PER_BLOCK
            end = begin + STEPS_PER_BLOCK
            a_order, b_order = order[mode]
            a_ids = a_order[begin * BATCH:end * BATCH]
            b_ids = b_order[(begin // dgca.META_EVERY) * BATCH:(end // dgca.META_EVERY) * BATCH]
            print(f"{arm} sampling block {block + 1}/8: {len(a_ids)} A, {len(b_ids)} B_meta", flush=True)
            samples = collect_timing.collect_block(backbone, adapter.eval(), data, a_ids, b_ids, block=block)
        record = fit_block(data, learner, mode, block, order, samples)
        record["seconds"] = time.monotonic() - start
        history.append(record)
        del samples
        dgca.atomic_checkpoint(dict(arm=arm, protocol=signature, adapter=adapter.state_dict(),
                                    selector=selector.state_dict(), opt=opt.state_dict(),
                                    meta_opt=meta_opt.state_dict(), history=history), checkpoint)
        warmup.write_json(dest / "progress.json", dict(last=record, completed_blocks=len(history), total_blocks=len(events)))
        print(arm, record, flush=True)
    teacher, generated = ([r for r in history if r["mode"] == mode] for mode in ("teacher", "generated"))
    counts = dict(teacher_updates=sum(r["a_updates"] for r in teacher), generated_updates=sum(r["a_updates"] for r in generated),
                  teacher_selector_updates=sum(r["b_updates"] for r in teacher),
                  generated_selector_updates=sum(r["b_updates"] for r in generated))
    assert tuple(counts.values()) == (2560, 512, 512, 102)
    for kind in (teacher, generated):
        assert sum(r["nonzero_outer"] for r in kind) > 0
    assert all(torch.isfinite(p).all() for component in (adapter, selector) for p in component.parameters())
    dgca.atomic_checkpoint(dict(width=128, state_dict=adapter.state_dict(), raw_weights=True,
                                deployment_alpha=ALPHA), dest / "adapter.pt")
    dgca.atomic_checkpoint(dict(state_dict=selector.state_dict()), dest / "selector.pt")
    warmup.write_json(done, dict(arm=arm, protocol_sha256=signature, alpha=ALPHA, order=proof, source=spec["source"],
                                adapter_sha256=warmup.sha(dest/"adapter.pt"), selector_sha256=warmup.sha(dest/"selector.pt"),
                                **initial, **counts, history=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("tail", "interleaved"))
    train(parser.parse_args().arm)
