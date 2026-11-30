"""Build model-independent text candidates and camera-local translation profiles."""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FULL = ROOT.parent
DATA = FULL.parent
sys.path.insert(0, str(FULL / "paired_win"))
from pair_data import SPLIT_SHA, partition

K = 32
STATIC_EPS = 1e-6


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def profile(row):
    with np.load(DATA / "features" / (row["clip_id"] + ".npz"), allow_pickle=False) as archive:
        step = archive["steps"][:, :3].astype(np.float64)
    if step.shape != (29, 3) or not np.isfinite(step).all():
        raise ValueError(f"Invalid local translation steps for {row['clip_id']}")
    parts = [np.r_[np.maximum(v, 0).sum(axis=0), np.maximum(-v, 0).sum(axis=0)]
             for v in np.array_split(step, 3)]
    hist = np.zeros(19, dtype=np.float32)
    magnitude = sum(x.sum() for x in parts)
    if magnitude <= STATIC_EPS:
        hist[-1] = 1
    else:
        hist[:18] = np.concatenate(parts) / magnitude
    return hist


def candidates(query_text, demo_text, query_source, demo_source):
    result = np.empty((len(query_text), K), dtype=np.int32)
    for start in range(0, len(query_text), 128):
        sl = slice(start, min(start + 128, len(query_text)))
        similarity = query_text[sl] @ demo_text.T
        similarity[query_source[sl, None] == demo_source[None, :]] = -np.inf
        # Keep original manifest order for ties, including duplicate captions.
        indices = np.argsort(-similarity, axis=1, kind="stable")[:, :K]
        if not np.isfinite(np.take_along_axis(similarity, indices, axis=1)).all():
            raise ValueError("Fewer than 32 eligible demonstrations")
        result[sl] = indices
    return result


def main():
    started = time.monotonic()
    train, feedback, held = partition()
    sources = [{r["source_id"] for r in block} for block in (train, feedback, held)]
    if tuple(map(len, (train, feedback, held))) != (19314, 3508, 1321) or any(
        one & two for i, one in enumerate(sources) for two in sources[:i]
    ):
        raise ValueError("Invalid cohort separation")
    train_ids, feedback_ids = [np.asarray([int(r["global_index"]) for r in rows], dtype=np.int32)
                               for rows in (train, feedback)]
    if np.any(np.diff(train_ids) <= 0):
        raise ValueError("A bank must be sorted by global ID for deterministic ties")
    text_path = DATA / "ranking/text_unit.npy"
    output, marker = ROOT / "prepared.npz", ROOT / "prepared.json"
    contract = dict(manifest_sha256=SPLIT_SHA, text_sha256=digest(text_path), code_sha256=digest(Path(__file__)),
                    retrieval="top 32 by cosine of frozen CLIP caption embedding; exclude same source, ties by global ID",
                    representation="3 temporal thirds (10/10/9) by 6 signed camera-local translation axes (+x,+y,+z,-x,-y,-z), normalized by whole-clip L1 travel, with numerical-static indicator",
                    static_epsilon=STATIC_EPS, n_train=len(train), n_feedback=len(feedback),
                    sources_train=len(sources[0]), sources_feedback=len(sources[1]))
    if marker.is_file():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved["contract"] != contract or digest(output) != saved["sha256"]:
            raise RuntimeError("Saved prepared data differs from this protocol")
        return

    with ThreadPoolExecutor(max_workers=8) as pool:
        hist = np.stack(list(pool.map(profile, train + feedback)))
    np.testing.assert_allclose(hist.sum(1), 1, atol=2e-7)
    print(f"Loaded local movement for {len(hist)} shots ({time.monotonic()-started:.1f}s)", flush=True)
    text = np.load(text_path, mmap_mode="r")
    train_text, feedback_text = text[train_ids].astype(np.float32), text[feedback_ids].astype(np.float32)
    for block in (train_text, feedback_text):
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("Invalid text features")
        block /= norms
    source_names = {s:i for i,s in enumerate(sorted(sources[0] | sources[1]))}
    train_src, feedback_src = [np.asarray([source_names[r["source_id"]] for r in rows])
                               for rows in (train, feedback)]
    train_cand = candidates(train_text, train_text, train_src, train_src)
    feedback_cand = candidates(feedback_text, train_text, feedback_src, train_src)
    if (train_src[train_cand] == train_src[:,None]).any() or (train_src[feedback_cand] == feedback_src[:,None]).any():
        raise RuntimeError("A demonstration shares the query source")
    temp = output.with_suffix(".tmp.npz")
    np.savez(temp, train_indices=train_ids, feedback_indices=feedback_ids, train_candidates=train_cand,
             feedback_candidates=feedback_cand, train_hist=hist[:len(train)], feedback_hist=hist[len(train):])
    temp.replace(output)
    summary = dict(contract=contract, sha256=digest(output), seconds=time.monotonic()-started,
                   static_train=int(hist[:len(train),-1].sum()), static_feedback=int(hist[len(train):,-1].sum()))
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temp.replace(marker)
    print(f"Saved paired candidates and motion targets ({summary['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
