"""Fixed A-only movement targets shared by all three GenDoP adapter arms."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
FULL = ROOT.parent
SHARED = FULL / "shared_selector"
sys.path.insert(0, str(FULL))
from shared_selector import train as shared_train
from paired_win.pair_data import partition

ARMS = ("weighted", "self", "uniform")
STRENGTH = 0.5
AUX_WEIGHT = 0.15


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, record):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


@lru_cache(maxsize=1)
def contract():
    train = read(SHARED / "training.json")
    prep = read(SHARED / "prepared.json")
    checks = [(SHARED / "selector.pt", train["selector_sha256"]), (SHARED / "prepared.npz", prep["sha256"]),
              (FULL.parent / "ranking/text_unit.npy", train["protocol"]["text_sha256"]),
              (FULL / "data/manifest.csv", prep["contract"]["manifest_sha256"]),
              (SHARED / "train.py", train["protocol"]["code_sha256"])]
    if (train["protocol"]["prepared_sha256"] != prep["sha256"]
            or any(digest(path) != expected for path, expected in checks)):
        raise ValueError("Frozen shared selector, data or features differ from the completed A-only training")
    return dict(selector_sha256=train["selector_sha256"], prepared_sha256=prep["sha256"],
                manifest_sha256=prep["contract"]["manifest_sha256"], text_sha256=train["protocol"]["text_sha256"],
                implementation_sha256=digest(Path(__file__)), shots=19314, candidates=32,
                targets=["self histogram", "equal mixture of 32", "raw frozen-selector mixture of same 32"],
                strength=STRENGTH, hint_weight=AUX_WEIGHT, sampled_histogram_weight=AUX_WEIGHT,
                trainable="adapter only", backbone="released frozen GenDoP", selector_updates=0,
                selector_training_shots=19314, epochs=10, sampled_rounds=2, eval_shots=1321,
                eval_roots=[20261124011, 20261124012, 20261124013])


@torch.inference_mode()
def prepare():
    data = ROOT / "targets.npz"
    marker = ROOT / "protocol.json"
    spec = contract()
    if marker.is_file():
        old = read(marker)
        if old["contract"] != spec or old["targets_sha256"] != digest(data):
            raise ValueError("Fixed adapter targets changed")
        return
    a, _, _ = partition()
    with np.load(SHARED / "prepared.npz", allow_pickle=False) as f:
        ids, refs, hist = (f[k] for k in ("train_indices", "train_candidates", "train_hist"))
    shared_train.check_indices(ids, refs, a, a)
    weights = torch.load(SHARED / "selector.pt", map_location="cpu", weights_only=True)
    model = shared_train.DemoSelector(weights["config"]).eval().requires_grad_(False)
    model.load_state_dict(weights["state_dict"])
    torch.set_num_threads(2)
    text = torch.from_numpy(np.load(FULL.parent / "ranking/text_unit.npy", mmap_mode="r")[ids].astype(np.float32))
    refs_t = torch.from_numpy(refs.astype(np.int64))
    profiles = torch.from_numpy(hist)
    scores = shared_train.text_agreement(text, text, refs_t)
    inferred = []
    for start in range(0, len(a), 256):
        sl = slice(start, start + 256)
        inferred.append(model(text[sl], profiles[refs_t[sl]], scores[sl]).softmax(-1).numpy())
    w = np.concatenate(inferred)
    mixtures = dict(self=hist, uniform=hist[refs].mean(axis=1),
                    weighted=np.einsum("ij,ijk->ik", w, hist[refs], optimize=True))
    for arr in (w, *mixtures.values()):
        if not np.isfinite(arr).all() or (arr < 0).any():
            raise ValueError("Invalid frozen target")
        np.testing.assert_allclose(arr.sum(1), 1, rtol=2e-6, atol=2e-7)
    if np.array_equal(mixtures["weighted"], mixtures["uniform"]):
        raise RuntimeError("Frozen selector gave the same target as uniform")
    tmp = data.with_suffix(".tmp.npz")
    np.savez(tmp, train_indices=ids, weights=w, **mixtures)
    tmp.replace(data)
    save(marker, dict(contract=spec, targets_sha256=digest(data),
                      train_ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()))
    print(f"Verified 3 fixed targets for {len(a)} training shots", flush=True)


@lru_cache(maxsize=3)
def lineage(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    prepare()
    return dict(arm=arm, protocol_sha256=digest(ROOT / "protocol.json"), selector_sha256=contract()["selector_sha256"],
                targets_sha256=read(ROOT / "protocol.json")["targets_sha256"])


def load_targets(arm):
    lineage(arm)
    with np.load(ROOT / "targets.npz", allow_pickle=False) as data:
        return torch.from_numpy(data[arm])


def hint_loss(hint, target, mask=None):
    """Read the same six hint channels as signed-motion logits in each of three phases."""
    values = hint.float().reshape(-1, 3, 100, 6)
    if mask is None:
        pooled = values.mean(dim=2)
        eligible = torch.ones(len(values), device=values.device, dtype=torch.bool)
    else:
        active = mask.reshape(-1, 3, 100, 1).to(values.dtype)
        counts = active.sum(2)
        pooled = (values * active).sum(2) / counts.clamp_min(1)
        eligible = counts.squeeze(-1).gt(0).all(1)
    logits = pooled.flatten(1)
    probabilities = torch.cat((logits, logits.new_zeros((len(logits), 1))), dim=1).softmax(1)
    tv = 0.5 * (probabilities - target).abs().sum(1)
    return (tv * eligible).sum() / eligible.sum().clamp_min(1)


def pose_hist(poses):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (30, 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Expected 30 finite c2w poses")
    aligned = np.linalg.inv(poses[0]) @ poses
    positions = aligned[:, :3, 3]
    scale = np.linalg.norm(positions, axis=1).max() + 1e-5
    step = np.linalg.solve(aligned[:-1, :3, :3], (np.diff(positions, axis=0) / scale)[..., None])[..., 0]
    parts = [np.r_[np.maximum(v, 0).sum(axis=0), np.maximum(-v, 0).sum(axis=0)]
             for v in np.array_split(step, 3)]
    mass = np.concatenate(parts)
    h = np.zeros(19, dtype=np.float32)
    if mass.sum() <= 1e-6:
        h[-1] = 1
    else:
        h[:18] = mass / mass.sum()
    return h


def generated_hist(native_tokens):
    if "evaluate_aligned" not in sys.modules:
        sys.path.insert(0, str(FULL.parent.parent / "pilot1200/aligned/scripts"))
    from evaluate_aligned import decode
    poses, _ = decode(native_tokens, "july")
    return None if poses is None else pose_hist(poses)


if __name__ == "__main__":
    prepare()
