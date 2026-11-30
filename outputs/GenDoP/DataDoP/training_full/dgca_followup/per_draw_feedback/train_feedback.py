"""Tail-schedule comparison with a same-seed per-trajectory cost difference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[4]))
from writer_lock import lock_writer


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "update_timing"
DEST = HERE / "model"
sys.path.insert(0, str(OLD))
import train_timing as timing
import collect_timing as collection

shared, dgca = timing.shared, timing.dgca
read, write, digest = timing.cal.read, timing.warmup.write_json, timing.warmup.sha


def signal(costs, baselines, old_group):
    gap = np.asarray(costs) - np.asarray(baselines)
    assert gap.shape == (3,) and np.isfinite(gap).all()
    mean = gap.mean()
    expected = mean + collection.train_pair.WEIGHT * np.tanh(mean / collection.train_pair.TEMPERATURE)
    np.testing.assert_allclose(old_group, expected, rtol=1e-10, atol=1e-10)
    return gap


class DrawFeedback:
    def __init__(self, original, data, split):
        self.original = original
        self.gaps = {}
        for local_id, (draws, offset, lengths, old_group) in original.by_id.items():
            key = data.rows[split][local_id]["clip_id"]
            with np.load(timing.cal.cl.DATA / "features" / (key + ".npz"), allow_pickle=False) as features:
                target = features["c2w"]
            costs = [timing.pilot.trajectory_cost(draw["native_ids"][offset, :length], target)[0]
                     for draw, length in zip(draws, lengths, strict=True)]
            self.gaps[local_id] = signal(costs, collection.reference_costs(split, key), old_group)

    def batch(self, local_ids, device="cuda"):
        result = self.original.batch(local_ids, device)
        gaps = np.stack([self.gaps[k] for k in collection.indices(local_ids)])
        # The original grouped advantage already occupies the three adjacent draws.
        result["adv"] = result["adv"] + torch.as_tensor(gaps.reshape(-1), dtype=torch.float32, device=device)
        return result


def check_signal():
    a = np.array([.30, .55, .48])
    b = np.array([.50, .50, .45])
    g = (a-b).mean()
    shaped = g + collection.train_pair.WEIGHT * np.tanh(g / collection.train_pair.TEMPERATURE)
    gaps = signal(a, b, shaped)
    np.testing.assert_allclose(gaps, [-.20,.05,.03], atol=1e-12)
    class Fake:
        def batch(self, ids, device):
            return {"adv": torch.tensor([shaped] * 3 + [0.] * 3, dtype=torch.float32, device=device)}
    dummy = object.__new__(DrawFeedback)
    dummy.original = Fake()
    dummy.gaps = {2: np.array([0.,0.,0.]), 9: gaps}
    result = dummy.batch([9,2], "cpu")
    np.testing.assert_allclose(result["adv"].numpy(), np.r_[shaped + gaps, np.zeros(3)], atol=1e-7)


def train():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(timing.SEED)
    adapter = timing.EffectiveAdapter().cuda()
    selector = dgca.Selector().cuda()
    opt = torch.optim.SGD(adapter.parameters(), lr=dgca.ADAPTER_LR, momentum=dgca.MOMENTUM,
                          weight_decay=dgca.WEIGHT_DECAY, foreach=False)
    meta_opt = torch.optim.AdamW(selector.parameters(), lr=dgca.SELECTOR_LR)
    learner = (adapter, selector, opt, meta_opt)
    data = shared.TrainingData()
    order = timing.orders()
    events = timing.schedule("tail")
    prior = read(OLD/"tail/protocol.json")
    prior_record = read(OLD/"tail/training.json")
    serialize = lambda val: json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(serialize(prior)).hexdigest() == prior_record["protocol_sha256"]
    actual = dict(alpha=timing.ALPHA, seed=timing.SEED, cohort_sha256=digest(shared.COHORT),
                  demo=data.signature, meta_every=dgca.META_EVERY,
                  order=timing.order_proof(order, read(shared.COHORT)),
                  teacher_learning_rates=[dgca.ADAPTER_LR, dgca.SELECTOR_LR],
                  generated_learning_rates=[timing.pilot.LR, timing.pilot.SELECTOR_LR],
                  initial_adapter_sha256=shared.weight_digest(adapter), initial_selector_sha256=shared.weight_digest(selector),
                  collector_sha256=digest(Path(collection.__file__)), trainer_sha256=digest(Path(timing.__file__)))
    assert all(prior[k] == v for k, v in actual.items()) and list(map(list, events)) == prior["schedule"]["tail"]
    spec = dict(prior, feedback="shared three-seed shot advantage plus raw same-seed per-draw cost difference",
                per_draw=dict(coefficient=1., definition="candidate_cost - same_seed_baseline_cost", scope=["A","B_meta"]),
                experiment_code_sha256=digest(Path(__file__)))
    signature = hashlib.sha256(serialize(spec)).hexdigest()
    checkpoint, done = DEST/"resume.pt", DEST/"training.json"
    if (DEST/"protocol.json").exists():
        assert read(DEST/"protocol.json") == spec
    write(DEST/"protocol.json", spec)
    if done.exists():
        prior_run = read(done)
        assert prior_run["protocol_sha256"] == signature and prior_run["adapter_sha256"] == digest(DEST/"adapter.pt")
        return
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["protocol"] == signature
        for obj, key in zip(learner, ("adapter","selector","opt","meta_opt"), strict=True):
            obj.load_state_dict(state[key])
        history = state["history"]
        assert [(r["mode"], r["block"]) for r in history] == events[:len(history)]
        del state
    backbone = None
    size = timing.STEPS_PER_BLOCK
    for mode, block in events[len(history):]:
        started = time.monotonic()
        samples = None
        if mode == "generated":
            if backbone is None:
                backbone = timing.cal.ev.july.old.build_model(geometry_token_offset=0)
                assert not any(p.requires_grad for p in backbone.parameters())
            lo, hi = block * size, (block + 1) * size
            a, b = order[mode]
            a = a[lo*timing.BATCH:hi*timing.BATCH]
            b = b[(lo//dgca.META_EVERY)*timing.BATCH:(hi//dgca.META_EVERY)*timing.BATCH]
            print(f"Sampling generated block {block+1}/8", flush=True)
            raw = collection.collect_block(backbone, adapter.eval(), data, a, b, block)
            samples = {split: DrawFeedback(value, data, split) for split, value in raw.items()}
            del raw
        record = timing.fit_block(data, learner, mode, block, order, samples)
        if mode == "teacher":
            record["control_mean_loss_difference"] = record["mean_loss"] - prior_record["history"][block]["mean_loss"]
        else:
            record["per_draw_minus_group_rms"] = {
                split: float(np.sqrt(np.mean(np.stack(list(part.gaps.values())) ** 2))) for split, part in samples.items()}
        del samples
        record["seconds"] = time.monotonic() - started
        history.append(record)
        dgca.atomic_checkpoint(dict(protocol=signature, adapter=adapter.state_dict(), selector=selector.state_dict(),
                                    opt=opt.state_dict(), meta_opt=meta_opt.state_dict(), history=history), checkpoint)
        write(DEST/"progress.json", dict(last=record, completed_blocks=len(history), total_blocks=len(events)))
        print(record, flush=True)
    counts = {}
    for mode in ("teacher", "generated"):
        portion = [r for r in history if r["mode"] == mode]
        counts[mode+"_updates"] = sum(r["a_updates"] for r in portion)
        counts[mode+"_selector_updates"] = sum(r["b_updates"] for r in portion)
        assert sum(r["nonzero_outer"] for r in portion) > 0
    assert all(v == prior_record[k] for k,v in counts.items())
    assert all(torch.isfinite(p).all() for net in (adapter, selector) for p in net.parameters())
    dgca.atomic_checkpoint(dict(width=128, state_dict=adapter.state_dict(), raw_weights=True,
                                deployment_alpha=timing.ALPHA), DEST/"adapter.pt")
    dgca.atomic_checkpoint(dict(state_dict=selector.state_dict()), DEST/"selector.pt")
    write(done, dict(arm="per_draw_tail", protocol_sha256=signature, alpha=timing.ALPHA, order=actual["order"],
                     initial_adapter_sha256=actual["initial_adapter_sha256"], initial_selector_sha256=actual["initial_selector_sha256"],
                     source=spec["source"], adapter_sha256=digest(DEST/"adapter.pt"), selector_sha256=digest(DEST/"selector.pt"),
                     matched_control_protocol_sha256=prior_record["protocol_sha256"], history=history, **counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check_signal()
    if not args.check:
        DEST.mkdir(exist_ok=True)
        with (DEST/"train.lock").open("a+b") as lock:
            if lock.seek(0, 2) == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            lock_writer(lock.fileno())
            train()
