"""On-policy block collection using three seed-matched GenDoP costs per shot."""
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import calibrate_strengths as cal
from train_variant import train_pair

PILOT = HERE.parent / "paired3_pilot"
BATCH = 16
REPEATS = 3
FIELDS = ("h", "logits", "visual", "native_ids", "behavior_logp", "support_bits")


@lru_cache(maxsize=1)
def reference_contract():
    cohort = cal.read(PILOT / "cohort.json")
    record = cal.read(PILOT / "collection_complete.json")
    cohort_hash = cal.ev.digest(PILOT / "cohort.json")
    if (record["cohort_sha256"] != cohort_hash or record["state"] != "complete"
            or not record["same_batch_baseline"] or cohort["backbone_sha256"] != cal.ev.BACKBONE
            or record["checkpoint_sha256"] != cohort["checkpoint_sha256"]
            or cohort["manifest_sha256"] != cal.ev.digest(cal.ev.MANIFEST)
            or cal.ev.weights("baseline")[1] != cal.ev.BACKBONE):
        raise ValueError("Frozen GenDoP baseline archive differs from the training cohort")
    return cohort_hash, record["checkpoint_sha256"]


@lru_cache(maxsize=1536)
def reference_costs(split, key):
    cohort_hash, archived_policy = reference_contract()
    root = PILOT / "samples" / ("A" if split == "A" else "B_meta") / key
    values = []
    for j in range(REPEATS):
        with np.load(root / f"rep{j}.npz", allow_pickle=False) as source:
            seed = cal.refs.reference_seed(key, j)
            if (str(source["clip_id"]) != key or int(source["seed"]) != seed or int(source["repeat"]) != j
                    or str(source["cohort_sha256"]) != cohort_hash
                    or str(source["checkpoint_sha256"]) != archived_policy):
                raise ValueError(f"Mismatched baseline provenance for {key}, seed index {j}")
            values.append(float(source["baseline_cost"]))
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite baseline error for {key}")
    return np.asarray(values)


def indices(a):
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.int64).reshape(-1).tolist()


class SplitSamples:
    def __init__(self):
        self.by_id = {}

    def batch(self, local_ids, device="cuda"):
        # Each shot contributes three adjacent draws, in seed-index order.
        selected = [self.by_id[k] for k in indices(local_ids)]
        batch = {}
        for name in FIELDS:
            values = [draw[name][offset] for draws, offset, _, _ in selected for draw in draws]
            batch[name] = torch.from_numpy(np.stack(values)).to(device)
        lengths = torch.as_tensor(np.concatenate([r[2] for r in selected]), device=device)
        batch["mask"] = torch.arange(300, device=device)[None] < lengths[:, None]
        batch["adv"] = torch.as_tensor([r[3] for r in selected], dtype=torch.float32,
                                        device=device).repeat_interleave(REPEATS)
        return batch


@torch.inference_mode()
def replay_check(adapter, draw, lengths):
    # Collection stores fp16 backbone outputs and fp32 sampled log probabilities.
    # Replay the actor from the stored features, using the collection-time top-k support.
    size = min(2, len(lengths))
    h = torch.from_numpy(draw["h"][:size]).cuda()
    visual = torch.from_numpy(draw["visual"][:size]).cuda()
    delta = adapter(h.float(), visual, torch.arange(300, device="cuda"))
    base = torch.from_numpy(draw["logits"][:size]).cuda().float()
    scores = base + F.pad(delta[..., 3:], (0, 3))
    bits = np.unpackbits(draw["support_bits"][:size], axis=-1, count=260, bitorder="little")
    allowed = torch.from_numpy(bits.astype(bool)).cuda()
    chosen = torch.from_numpy(draw["native_ids"][:size, :300]).cuda().long()
    logp = scores.masked_fill(~allowed, -torch.inf).log_softmax(-1).gather(-1, chosen[..., None]).squeeze(-1)
    valid = torch.arange(300, device="cuda")[None] < torch.as_tensor(lengths[:size], device="cuda")[:, None]
    difference = (logp - torch.from_numpy(draw["behavior_logp"][:size, :300]).cuda()).abs()[valid]
    q99 = torch.quantile(difference, .99).item()
    if not torch.isfinite(difference).all() or q99 >= .03:
        raise ValueError(f"Sampled-policy probability replay failed, q99={q99}")
    return q99


def collect_split(backbone, adapter, data, split, requested, block):
    result = SplitSamples()
    unique = list(dict.fromkeys(indices(requested)))
    started = time.perf_counter()
    for i in range(0, len(unique), BATCH):
        local = unique[i:i+BATCH]
        rows = [data.rows[split][k] for k in local]
        keys = [r["clip_id"] for r in rows]
        draws, requests, truth = [], [], []
        for key, row in zip(keys, rows, strict=True):
            with np.load(cal.cl.DATA / "features" / (key + ".npz"), allow_pickle=False) as f:
                requests.append((row["movement"], f["visual"].astype(np.float32)))
                truth.append(f["c2w"])
        baselines = np.stack([reference_costs(split, key) for key in keys])
        costs = np.empty_like(baselines)
        lengths = np.empty(costs.shape, dtype=np.int16)
        for j in range(REPEATS):
            seeds = [cal.refs.reference_seed(key, j) for key in keys]
            draw = cal.cl.sampling.collect(backbone, adapter, requests, seeds)
            ids = draw["native_ids"]
            eos = ids == backbone.opt.eos_token_id
            lengths[:, j] = np.where(eos.any(1), eos.argmax(1) + 1, ids.shape[1])
            if (ids.shape != (len(keys), 301) or draw["behavior_logp"].shape != ids.shape
                    or not np.isfinite(draw["behavior_logp"]).all() or np.any(ids < 0) or np.any(ids >= 260)):
                raise ValueError("Unexpected native sampling result")
            acts = ids[:, :300]
            packed = np.take_along_axis(draw["support_bits"], (acts // 8)[..., None], axis=-1)[..., 0]
            if not np.all((packed >> (acts % 8)) & 1):
                raise ValueError("Sampled action outside recorded support")
            if split == "A" and i == 0 and j == 0:
                q99 = replay_check(adapter, draw, lengths[:, j])
                if block == 0:
                    ordinary = cal.ev.july.rollout(backbone, [r[0] for r in requests], seeds, "july",
                                                   adapter, torch.from_numpy(draw["visual"]).cuda())
                    for seq, length, ref in zip(ids, lengths[:, j], ordinary, strict=True):
                        np.testing.assert_array_equal(seq[:length], ref)
                print(f"block {block} actor replay q99={q99:.5g}", flush=True)
            for n, (seq, length, target) in enumerate(zip(ids, lengths[:, j], truth, strict=True)):
                costs[n, j] = cal.cl.pilot.trajectory_cost(seq[:length], target)[0]
            draws.append(draw)
        if not np.isfinite(costs).all():
            raise ValueError("Non-finite trajectory cost")
        gap = (costs - baselines).mean(1)
        advantages = gap + train_pair.WEIGHT * np.tanh(gap / train_pair.TEMPERATURE)
        for n, key in enumerate(local):
            result.by_id[key] = (draws, n, lengths[n], float(advantages[n]))
        if i == 0 or (i + len(local)) % 64 == 0 or i + len(local) == len(unique):
            print(f"block {block} {split} {i+len(local)}/{len(unique)} shots, "
                  f"{time.perf_counter()-started:.1f}s", flush=True)
    return result


@torch.inference_mode()
def collect_block(backbone, adapter, data, a_ids, b_ids, block=0):
    previous = adapter.training
    adapter.eval()
    try:
        return {s: collect_split(backbone, adapter, data, s, ids, block)
                for s, ids in (("A", a_ids), ("B", b_ids))}
    finally:
        adapter.train(previous)
