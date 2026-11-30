"""One resumed actor/selector update pass, with one paired cost per three-draw shot."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

sys.path.append(str(Path(__file__).resolve().parents[4]))
from writer_lock import lock_writer

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from train_variant import DemonstrationTargets, FULL, pair_data, train_pair
from baselines import reference_seed

cl = train_pair.cl
pilot = cl.pilot
EVENT = OUT.parent / "event"
START = EVENT / "training/round1/models"
ALPHA = 0.5
STEPS = 256
FIELDS = ("h", "logits", "visual", "native_ids", "behavior_logp", "support_bits")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_signal(costs, baseline):
    if costs.shape != baseline.shape or costs.ndim != 2 or costs.shape[1] != 3:
        raise ValueError("Each shot needs three paired model and baseline costs")
    gap = (costs - baseline).mean(axis=1)
    return gap + train_pair.WEIGHT * np.tanh(gap / train_pair.TEMPERATURE)


def load_group(split, keys, indices, collection, device="cuda"):
    stacks = {field: [] for field in FIELDS}
    n = len(indices)
    costs = np.empty((n, 3), np.float64)
    baseline = np.empty_like(costs)
    lens = []
    for j, local in enumerate(indices.tolist()):
        key = keys[local]
        for r in range(3):
            with np.load(OUT / "samples" / split / key / f"rep{r}.npz", allow_pickle=False) as d:
                if (str(d["clip_id"]) != key or int(d["repeat"]) != r or
                    int(d["seed"]) != reference_seed(key, r) or float(d["alpha"]) != ALPHA or
                    str(d["checkpoint_sha256"]) != collection["checkpoint_sha256"] or
                    str(d["cohort_sha256"]) != collection["cohort_sha256"]):
                    raise ValueError(f"Unexpected behavior provenance for {key}, draw {r}")
                for field in FIELDS:
                    stacks[field].append(d[field])
                length = int(d["length"])
                if not 0 < length <= 301:
                    raise ValueError(f"Invalid sequence length {length} for {key}")
                lens.append(length)
                costs[j, r] = d["measure"][0]
                baseline[j, r] = d["baseline_cost"].item()
    signal = group_signal(costs, baseline)
    if not np.isfinite(signal).all():
        raise ValueError("Non-finite grouped feedback")
    batch = {k: torch.from_numpy(np.stack(v)).to(device) for k, v in stacks.items()}
    batch["mask"] = torch.arange(300, device=device)[None] < torch.tensor(lens, device=device)[:, None]
    batch["adv"] = torch.as_tensor(signal, dtype=torch.float32, device=device).repeat_interleave(3)
    return batch


def actor(batch, raw_delta):
    # The released actor averages over 300 positions. Normalize over valid positions
    # in each draw instead, so an early EOS does not downweight the shot's feedback.
    effective = dict(batch, adv=batch["adv"] * (300 / batch["mask"].sum(dim=1)))
    return pilot.actor(effective, ALPHA * raw_delta)


def cpu_check():
    torch.set_num_threads(2)
    costs = np.array([[.1, 1., .7], [.9, .3, .3], [.3, .3, .3]])
    ref = np.array([[.8, .5, .2], [.1, .9, .8], [.3, .3, .3]])
    signal = group_signal(costs, ref)
    assert signal[0] > 0 and signal[1] < 0 and signal[2] == 0
    np.testing.assert_allclose(signal, group_signal(costs[:, ::-1], ref[:, ::-1]))
    assert not np.isclose(signal[0], ((costs-ref) + .1*np.tanh((costs-ref)/.1)).mean(1)[0])
    # Equal ratios at collection parameters must recover the shot signal even for
    # unequal valid lengths. Check scaling and gradients in native token space.
    torch.manual_seed(123)
    n, m = 6, 4
    logits = torch.randn(n, m, 260)
    delta = torch.randn_like(logits).requires_grad_()
    actions = torch.randint(0, 257, (n, m))
    adjusted = logits + F.pad(ALPHA*delta.detach()[..., 3:], (0,3))
    old_logp = adjusted.log_softmax(-1).gather(-1, actions[...,None]).squeeze(-1)
    batch = dict(logits=logits, native_ids=actions, behavior_logp=old_logp,
                 support_bits=torch.ones_like(logits, dtype=torch.bool),
                 mask=torch.arange(m)[None] < torch.tensor([2,3,4,4,2,1])[:,None],
                 adv=torch.tensor([1., 1., 1., -.4, -.4, -.4]))
    loss = actor(batch, delta)
    torch.testing.assert_close(loss, batch["adv"].mean())
    grad = torch.autograd.grad(loss, delta)[0]
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad[~batch["mask"]]) == 0 and grad.abs().sum() > 0


def replay_check():
    """Compare the frozen actor's initial replay with stored on-policy log-probabilities."""
    cohort = read(OUT/"cohort.json")
    provenance = dict(checkpoint_sha256=cl.digest(START/"adapter.pt"), cohort_sha256=cl.digest(OUT/"cohort.json"))
    batch = load_group("A",cohort["A"],torch.arange(4),provenance,device="cpu")
    adapter = pilot.load_adapter(START/"adapter.pt")
    with torch.no_grad():
        raw = adapter(batch["h"], batch["visual"], torch.arange(300))
        scores = batch["logits"].float() + F.pad(ALPHA*raw[...,3:],(0,3))
        idx = torch.arange(260)
        support = ((batch["support_bits"][...,idx//8] >> (idx%8).byte()) & 1).bool()
        lp = scores.masked_fill(~support,-torch.inf).log_softmax(-1)
        actual = lp.gather(-1,batch["native_ids"][:,:300,None].long()).squeeze(-1)
        error = (actual - batch["behavior_logp"][:,:300]).abs()[batch["mask"]]
    q99 = torch.quantile(error,.99).item()
    if not error.isfinite().all() or q99 >= .03:
        raise ValueError(f"Initial actor replay failed: 99th percentile error {q99}")
    return dict(shots=4,draws=12,valid_tokens=error.numel(),q99_logp_error=q99,max_logp_error=error.max().item())


def save_stage(step, adapter, selector, opt, meta_opt, mean, std, protocol_hash, records):
    folder = OUT / "models" / f"step{step}"
    folder.mkdir(parents=True, exist_ok=True)
    pilot.atomic_checkpoint(dict(width=128, state_dict=adapter.state_dict(), variant="paired3_pilot",
                                 step=step, residual_strength=1.0), folder / "adapter.pt")
    pilot.atomic_checkpoint(dict(state_dict=selector.state_dict(), mean=mean.cpu(), std=std.cpu()),
                            folder / "selector_training_only.pt")
    pilot.atomic_checkpoint(dict(adapter=opt.state_dict(), selector=meta_opt.state_dict()), folder / "optimizers.pt")
    info = dict(step=step, protocol_sha256=protocol_hash, adapter_sha256=cl.digest(folder/"adapter.pt"),
                selector_sha256=cl.digest(folder/"selector_training_only.pt"), optimizers_sha256=cl.digest(folder/"optimizers.pt"),
                records=records)
    cl.write_json(folder/"stage.json", info)
    return info


def stage_info(step, protocol_hash):
    folder = OUT / "models" / f"step{step}"
    if not (folder / "stage.json").is_file():
        return None
    item = read(folder / "stage.json")
    for name, key in (("adapter.pt", "adapter"), ("selector_training_only.pt", "selector"), ("optimizers.pt", "optimizers")):
        assert cl.digest(folder/name) == item[key+"_sha256"]
    assert item["step"] == step and item["protocol_sha256"] == protocol_hash
    return item


def run():
    cpu_check()
    torch.manual_seed(pilot.SEED + 2)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    collection = read(OUT / "collection_complete.json")
    cohort = read(OUT / "cohort.json")
    source = read(EVENT / "training/round1/training.json")["outputs"]
    assert collection["state"] == "complete" and collection["alpha"] == ALPHA
    assert collection["cohort_sha256"] == cl.digest(OUT/"cohort.json")
    assert collection["draws"] == 3840 and collection["same_batch_baseline"]
    replay = replay_check()
    assert cl.digest(START/"adapter.pt") == collection["checkpoint_sha256"] == source["adapter.pt"]
    for name in ("selector_training_only.pt", "optimizers.pt"):
        assert cl.digest(START/name) == source[name]
    keys_a, keys_b = cohort["A"], cohort["B_meta"]
    assert len(keys_a) == len(set(keys_a)) == 1024 and len(keys_b) == len(set(keys_b)) == 256
    a, feedback, held = pair_data.partition()
    ai = {r["clip_id"]: i for i,r in enumerate(a)}
    a_map = torch.tensor([ai[k] for k in keys_a])
    src = {r["clip_id"]:r["source_id"] for r in feedback}
    assert {src[k] for k in keys_b}.isdisjoint(src[k] for k in cohort["B_select"])
    assert set(keys_b).isdisjoint(r["clip_id"] for r in held)
    targets = DemonstrationTargets("event")
    protocol = dict(version=1, cohort_file_sha256=cl.digest(OUT/"cohort.json"),
                    collection_file_sha256=cl.digest(OUT/"collection_complete.json"), source_checkpoints=source,
                    code_sha256=cl.digest(Path(__file__)), demo=targets.signature, alpha=ALPHA,
                    signal="d + 0.1*tanh(d/0.1), d=mean(new-baseline over 3 paired seeds)",
                    actor="Shared shot cost for three sampled draws, equal draw weighting over valid tokens",
                    eligible_shots=len(keys_a), meta_shots=len(keys_b), train_shots_per_batch=4,
                    raw_checkpoints=[128,256], meta_every=4)
    protocol_path = OUT/"train_protocol.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError("Training protocol mismatch")
    cl.write_json(protocol_path, protocol)
    fingerprint = cl.digest(protocol_path)
    stages = {f"step{i}": stage_info(i, fingerprint) for i in (128,256)}
    done = OUT/"train_complete.json"
    if done.exists():
        assert read(done)["protocol_sha256"] == fingerprint and all(stages.values())
        return
    start_step = max((info["step"] for info in stages.values() if info), default=0)
    init = OUT/"models"/f"step{start_step}" if start_step else START
    records = stages[f"step{start_step}"]["records"].copy() if start_step else []
    teacher = cl.Teachers(a, np.asarray([int(r["global_index"]) for r in a]))
    refs = torch.from_numpy(np.load(FULL/"data/train_references.npy").astype("int64")).cuda()
    assert refs.shape == (len(a),32)
    adapter = pilot.load_adapter(init/"adapter.pt").cuda().train()
    ss = torch.load(init/"selector_training_only.pt", map_location="cpu", weights_only=True)
    selector = pilot.Selector().cuda().train()
    selector.load_state_dict(ss["state_dict"])
    mean, std = ss["mean"].cuda(), ss["std"].cuda()
    motion = (teacher.motion - mean) / std
    target_for = targets.bind(mean, std, "cuda")
    opt = torch.optim.SGD(adapter.parameters(), lr=pilot.LR, momentum=.9, weight_decay=1e-4, foreach=False)
    meta_opt = torch.optim.AdamW(selector.parameters(), lr=pilot.SELECTOR_LR)
    osaved = torch.load(init/"optimizers.pt", map_location="cpu", weights_only=True)
    opt.load_state_dict(osaved["adapter"])
    meta_opt.load_state_dict(osaved["selector"])
    pos = torch.arange(300, device="cuda")
    params = tuple(adapter.parameters())
    phi = tuple(selector.parameters())
    seed = pilot.SEED + 200
    batches = torch.randperm(len(keys_a), generator=torch.Generator().manual_seed(seed)).split(4)
    feedback_batches = torch.randperm(len(keys_b), generator=torch.Generator().manual_seed(seed+1)).split(4)
    assert len(batches) == STEPS and len(feedback_batches) == STEPS//4
    started = time.perf_counter()
    for step, indices in enumerate(batches,1):
        if step <= start_step:
            continue
        outer = step % 4 == 0
        sampled = load_group("A", keys_a, indices, collection)
        a_ids = a_map[indices]
        truth = teacher.batch(a_ids)
        ix = a_ids.cuda()
        delta, hint = adapter.predict(sampled["h"], sampled["visual"], pos)
        policy = actor(sampled, delta)
        ce = pilot.ce(truth["logits"], ALPHA*adapter(truth["h"], truth["visual"], pos), truth["tokens"])
        neighbors = refs[ix]
        with torch.set_grad_enabled(outer):
            weights = selector(teacher.text[ix], teacher.image[ix], teacher.text[neighbors], teacher.image[neighbors], motion[neighbors])
            target = target_for(ix, neighbors, weights, motion, pos//100)
        hint_error = F.smooth_l1_loss(hint, target.repeat_interleave(3,dim=0), reduction="none").mean(-1)
        valid = sampled["mask"]
        hint_loss = ((hint_error*valid).sum(-1) / valid.sum(-1)).mean()
        loss = pilot.ACTOR_WEIGHT*policy + pilot.TEACHER_WEIGHT*ce + pilot.HINT_WEIGHT*hint_loss
        record = dict(step=step, actor=policy.item(), teacher_ce=ce.item(), hint=hint_loss.item())
        opt.zero_grad(set_to_none=True)
        if outer:
            grads = torch.autograd.grad(loss, params, create_graph=True)
            fast = pilot.virtual_sgd(adapter, grads, opt)
            sampled_b = load_group("B_meta", keys_b, feedback_batches[step//4-1], collection)
            raw = functional_call(adapter, fast, (sampled_b["h"], sampled_b["visual"], pos))
            feedback_loss = actor(sampled_b, raw)
            meta_grads = torch.autograd.grad(feedback_loss, phi)
            meta_opt.zero_grad(set_to_none=True)
            for param, g in zip(phi, meta_grads, strict=True):
                param.grad = g.detach()
            norm = torch.stack([g.square().sum() for g in meta_grads]).sum().sqrt().item()
            record.update(outer_actor=feedback_loss.item(), selector_gradient=norm)
            for param, g in zip(params, grads, strict=True):
                param.grad = g.detach()
        else:
            loss.backward()
        if not np.isfinite(list(record.values())).all():
            raise FloatingPointError(f"Non-finite objective at step {step}")
        if outer:
            meta_opt.step()
        opt.step()
        records.append(record)
        if step % 32 == 0:
            cl.write_json(OUT/"train_progress.json", dict(step=step,total=STEPS,elapsed_s=time.perf_counter()-started))
            print(f"step {step}/{STEPS}", flush=True)
        if step in (128,256):
            if not all(p.isfinite().all() for p in (*params,*phi)):
                raise FloatingPointError("Non-finite checkpoint")
            norms = [r["selector_gradient"] for r in records if "selector_gradient" in r]
            if not any(n > 0 for n in norms):
                raise RuntimeError("Selector had no outer-feedback gradient")
            stages[f"step{step}"] = save_stage(step,adapter,selector,opt,meta_opt,mean,std,fingerprint,records.copy())
    cl.write_json(done, dict(state="complete", protocol_sha256=fingerprint, alpha=ALPHA,
                             adapter_updates=STEPS, selector_updates=STEPS//4,
                             behavior_replay_check=replay,
                             nonzero_selector_updates=sum(r.get("selector_gradient",0)>0 for r in records),
                             stages={k:{f:v for f,v in info.items() if f != "records"} for k,info in stages.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-replay", action="store_true")
    args = parser.parse_args()
    if args.check or args.check_replay:
        cpu_check()
        print("Passed grouped paired feedback, alpha, token-mask, and equal-draw gradient checks.")
        if args.check_replay:
            print(replay_check())
    else:
        with (OUT/"train.lock").open("a+b") as lock:
            if lock.seek(0,2) == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            lock_writer(lock.fileno())
            run()
