"""Shared split and training-only translation KL for the three mix pilot arms."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
FULL = ROOT.parent
sys.path.append(str(FULL / "paired_win"))
from pair_data import SPLIT_SHA, partition

ARMS = ("K0", "K1", "K2")
LAMBDA = 0.02
SEED = 20261123


def write_record(path, data):
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def rank(key, value):
    return hashlib.sha256(f"mix-kl-pilot-v1/{key}/{value}".encode()).digest()


def sample(rows, key, n):
    chosen = sorted(rows, key=lambda r: rank(key, r["clip_id"]))[:n]
    if len(chosen) != n:
        raise ValueError(f"Insufficient {key} rows")
    return sorted(chosen, key=lambda r: int(r["global_index"]))


@lru_cache(maxsize=1)
def splits():
    all_a, pool, held = partition()
    sources = sorted({r["source_id"] for r in pool}, key=lambda s: rank("B-sources", s))
    dev_sources = set(sources[:len(sources) // 2])
    train = sample(all_a, "A", 1024)
    fit = sample([r for r in pool if r["source_id"] not in dev_sources], "B-fit", 256)
    dev = sample([r for r in pool if r["source_id"] in dev_sources], "B-dev", 256)
    groups = [{r["source_id"] for r in rows} for rows in (all_a, fit, dev, held)]
    if any(g & h for i, g in enumerate(groups) for h in groups[:i]):
        raise ValueError("Source overlap between training, feedback, development or historical validation")
    spec = dict(manifest_sha256=SPLIT_SHA, training_seed=SEED, evaluation_roots=[20261124011,20261124012,20261124013],
                strength=0.5, lambda_translation=LAMBDA, references="32 pre-ranked cross-source shots from full A",
                demo_mix=[0.75,0.25], epochs=10, rollout_rounds=2,
                training=[r["clip_id"] for r in train], feedback=[r["clip_id"] for r in fit],
                development=[r["clip_id"] for r in dev])
    dest = ROOT / "protocol.json"
    if dest.exists():
        if json.loads(dest.read_text(encoding="utf-8")) != spec:
            raise ValueError("Pilot split or protocol changed")
    else:
        write_record(dest, spec)
    return all_a, train, fit, dev


@lru_cache(maxsize=1)
def direction_scores():
    all_a, train, _, _ = splits()
    global_rows = np.asarray([int(r["global_index"]) for r in all_a])
    lookup = {r["clip_id"]: i for i, r in enumerate(all_a)}
    refs_file = FULL / "data/train_references.npy"
    with refs_file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "e75f83fbe242689ef403373ecd0b7df7a4005373bb2121eacfccc920d8764a6b":
        raise ValueError("Unexpected demonstration ranking")
    refs = np.load(refs_file)[[lookup[r["clip_id"]] for r in train]]
    motion = np.load(FULL.parent / "ranking/motion_phase.npy", mmap_mode="r")
    vectors = motion[global_rows[refs], :, :3].astype(np.float64)
    speed = np.linalg.norm(vectors, axis=-1)
    threshold = np.quantile(speed[speed > 0], 0.10)
    moving = speed > threshold
    unit = np.divide(vectors, speed[..., None], out=np.zeros_like(vectors), where=moving[..., None])
    votes = moving.sum(axis=1)
    agreement = np.linalg.norm(unit.sum(axis=1), axis=-1) / votes.clip(min=1)
    if not np.isfinite(agreement).all() or agreement.max() > 1.000001:
        raise ValueError("Invalid direction scores")
    return {r["clip_id"]: i for i, r in enumerate(train)}, agreement, votes >= 8


def coefficients(rows, counts=None):
    lookup, scores, valid = direction_scores()
    ids = [lookup[r["clip_id"]] for r in rows]
    scores, valid = scores[ids], valid[ids]
    count = np.full_like(scores, 30.) if counts is None else np.asarray(counts, dtype=np.float64)
    if count.shape != scores.shape or not np.isfinite(count).all() or np.any(count < 0):
        raise ValueError("Expected valid translation counts for each shot and phase")
    total = (count * valid).sum(axis=0)
    mean = (count * valid * scores).sum(axis=0) / total.clip(min=1)
    weight = LAMBDA * (1 + 0.5 * np.where(valid, mean - scores, 0))
    np.testing.assert_allclose((weight * count).sum(axis=0), LAMBDA * count.sum(axis=0), rtol=1e-6)
    return torch.from_numpy(weight.astype(np.float32))


def kl_loss(arm, base_native, delta_external, mask, coeff):
    """Reverse KL before top-k. Inputs use native backbone and already-scaled external residual."""
    if arm == "K0":
        return delta_external.new_zeros(())
    if arm not in ARMS or base_native.shape != delta_external.shape or base_native.size(-1) != 260:
        raise ValueError("Invalid KL inputs")
    length = base_native.shape[1]
    pos = torch.arange(length, device=base_native.device)
    pos = pos[(pos % 10 >= 4) & (pos % 10 <= 6)]
    # July at translation slots permits native rows 3..259. External 3..259
    # modify native 0..256. The last three legal native scores stay frozen.
    ref = base_native.detach()[:, pos, 3:].float()
    residual = F.pad(delta_external[:, pos, 6:].float(), (0, 3))
    logq = F.log_softmax(ref, dim=-1)
    logp = F.log_softmax(ref + residual, dim=-1)
    pointwise = (logp.exp() * (logp - logq)).sum(dim=-1)
    active = mask[:, pos].to(device=ref.device, dtype=ref.dtype)
    weight = coeff.detach().to(device=ref.device, dtype=ref.dtype)[:, pos // 100]
    return (pointwise * weight * active).sum() / active.sum().clamp_min(1)
