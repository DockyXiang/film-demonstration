"""Align A-only demonstration motion increments before building auxiliary targets."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit, prange, set_num_threads

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
OUT = HERE / "event_targets"
METHOD = "adaptive-3-windows-monotone-dtw-v1"
WINDOW_PRIOR = 0.002
WARP_STEP_COST = 0.03
TIME_PRIOR = 0.05
MIN_WINDOW = 3


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized_motion(steps):
    """Preserve direction and relative speed, with separate scales for linear and angular motion."""
    groups = steps.reshape(len(steps), 29, 2, 3)
    speed = np.linalg.norm(groups, axis=-1)
    typical = np.percentile(speed, 85, axis=1)
    floors = np.array([max(1e-6, 0.1 * np.median(vals[vals > 1e-6]))
                       if np.any(vals > 1e-6) else 1e-6 for vals in typical.T])
    scale = np.maximum(typical, floors)[:, None, :]
    # Clip spike magnitudes without distorting vector direction.
    scaled = groups / np.maximum(scale, speed / 2.0)[:, :, :, None]
    scaled = scaled.reshape(steps.shape).astype(np.float32)
    pad = np.pad(scaled, ((0, 0), (1, 1), (0, 0)), mode="edge")
    smooth = 0.25 * pad[:, :-2] + 0.5 * pad[:, 1:-1] + 0.25 * pad[:, 2:]
    return np.ascontiguousarray(smooth), floors.tolist()


@njit
def query_cuts(query):
    """Choose two change points using within-window motion variation and a weak equal-time prior."""
    n = len(query)
    prefix = np.zeros((n + 1, 6), dtype=np.float64)
    for t in range(n):
        for d in range(6):
            prefix[t + 1, d] = prefix[t, d] + query[t, d]
    # With constant total squared norm, least within-window SSE maximizes sum(sum(x)^2/n).
    segment = np.zeros((n + 1, n + 1), dtype=np.float64)
    for lo in range(n):
        for hi in range(lo + MIN_WINDOW, n + 1):
            square_sum = 0.0
            for d in range(6):
                square_sum += (prefix[hi, d] - prefix[lo, d]) ** 2
            segment[lo, hi] = square_sum / (hi - lo)
    best = -np.inf
    first, last = 10, 20
    for a in range(MIN_WINDOW, n - 2 * MIN_WINDOW + 1):
        for b in range(a + MIN_WINDOW, n - MIN_WINDOW + 1):
            score = segment[0, a] + segment[a, b] + segment[b, n]
            score -= WINDOW_PRIOR * ((a - 10) ** 2 + (b - 20) ** 2)
            if score > best:
                first, last, best = a, b, score
    return first, last


@njit
def align_pair(query, demo, demo_raw, a, b):
    """Warp the demo onto the query clock then average original 6D values within query windows."""
    n = len(query)
    prev = np.full(n + 1, np.inf)
    curr = np.empty(n + 1)
    prev[0] = 0.0
    direction = np.empty((n, n), dtype=np.int8)
    for t in range(n):
        curr[0] = np.inf
        for j in range(n):
            best, move = prev[j], 0
            if prev[j + 1] + WARP_STEP_COST < best:
                best, move = prev[j + 1] + WARP_STEP_COST, 1
            if curr[j] + WARP_STEP_COST < best:
                best, move = curr[j] + WARP_STEP_COST, 2
            cost = TIME_PRIOR * ((t - j) / (n - 1)) ** 2
            for d in range(6):
                cost += (query[t, d] - demo[j, d]) ** 2
            curr[j + 1] = cost + best
            direction[t, j] = move
        prev, curr = curr, prev
    # A demo step may align to several query steps. Give each query step equal weight within its window.
    aligned = np.zeros((n, 6), dtype=np.float64)
    count = np.zeros(n, dtype=np.int64)
    t, j = n - 1, n - 1
    while t >= 0 and j >= 0:
        count[t] += 1
        for d in range(6):
            aligned[t, d] += demo_raw[j, d]
        move = direction[t, j]
        if move != 2:
            t -= 1
        if move != 1:
            j -= 1
    output = np.zeros((3, 6), dtype=np.float32)
    for t in range(n):
        phase = 0 if t < a else (1 if t < b else 2)
        length = a if phase == 0 else (b - a if phase == 1 else n - b)
        for d in range(6):
            output[phase, d] += aligned[t, d] / (count[t] * length)
    return output


@njit(parallel=True)
def make_targets(motion, raw, refs, targets, boundaries):
    for i in prange(len(refs)):
        first, last = query_cuts(motion[i])
        boundaries[i, 0], boundaries[i, 1] = first, last
        for k in range(refs.shape[1]):
            j = refs[i, k]
            targets[i, k] = align_pair(motion[i], motion[j], raw[j], first, last)


def check_alignment():
    query = np.zeros((29, 6), np.float32)
    query[:8, 0] = 1
    demo = np.zeros_like(query)
    demo[:18, 0] = 1
    query_motion, demo_motion = normalized_motion(np.stack([query, demo]))[0]
    a, b = query_cuts(query_motion)
    aligned = align_pair(query_motion, demo_motion, demo, a, b)
    labels = np.digitize(np.arange(29), [a, b])
    direct = np.stack([demo[x].mean(0) for x in np.array_split(np.arange(29), 3)])
    direct = direct[np.digitize(np.arange(29), [10, 20])]
    assert min(abs(a - 8), abs(b - 8)) <= 1
    assert np.mean((aligned[labels] - query) ** 2) < 0.15 * np.mean((direct - query) ** 2)
    # Reversed transition order cannot be matched to the original with a monotone warping path.
    reverse = demo[::-1].copy()
    reverse_motion = normalized_motion(reverse[None])[0][0]
    wrong = align_pair(query_motion, reverse_motion, reverse, a, b)
    assert np.mean((wrong[labels] - query) ** 2) > np.mean((aligned[labels] - query) ** 2)
    late_query, early_demo = query[::-1].copy(), demo[::-1].copy()
    late, early = normalized_motion(np.stack([late_query, early_demo]))[0]
    a, b = query_cuts(late)
    matching = align_pair(late, early, early_demo, a, b)
    assert matching[0, 0] < 0.1 and matching[-1, 0] > 0.9
    static = np.zeros_like(query)
    assert query_cuts(static) == (10, 20)
    assert np.array_equal(align_pair(static, static, static, 10, 20), np.zeros((3, 6)))
    phases = np.digitize(np.minimum(np.arange(300) // 10, 28), [10,20])
    assert np.array_equal(phases, np.arange(300) // 100)


def publish_array(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.save(stream, data, allow_pickle=False)
    temp.replace(path)


def main():
    set_num_threads(6)
    check_alignment()
    print("Synthetic checks passed: starts, stops, reversed order, static, token mapping.", flush=True)
    manifest = FULL / "data/manifest.csv"
    refs_path = FULL / "data/train_references.npy"
    audit = json.loads((FULL / "data/split_audit.json").read_text(encoding="utf-8"))
    stamp = dict(method=METHOD, script_sha256=digest(Path(__file__)), manifest_sha256=digest(manifest),
                 references_sha256=digest(refs_path), input_split="A", queries=19314, candidates_per_query=32)
    assert stamp["manifest_sha256"] == audit["manifest_sha256"]
    assert stamp["references_sha256"] == audit["references_sha256"]
    OUT.mkdir(parents=True, exist_ok=True)
    ready = OUT / "ready.json"
    outputs = ("target_candidates", "phases")
    if ready.exists():
        old = json.loads(ready.read_text(encoding="utf-8"))
        if not all(old[k] == v for k, v in stamp.items()):
            raise ValueError("Existing event cache uses different inputs or code")
        assert all(old[f"{k}_sha256"] == digest(OUT / f"{k}.npy") for k in outputs)
        print("Existing event cache verified.", flush=True)
        return
    refs = np.load(refs_path, allow_pickle=False)
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "A"]
    assert refs.shape == (len(rows), 32) == (19314,32)
    source = np.array([r["source_id"] for r in rows])
    assert ((refs >= 0) & (refs < len(rows))).all() and (source[refs] != source[:,None]).all()
    def load_shot(row):
        with np.load(FULL.parent / "features" / (row["clip_id"] + ".npz"), allow_pickle=False) as cache:
            return cache["steps"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        raw = np.stack(list(pool.map(load_shot, rows)))
    assert raw.dtype == np.float32 and raw.shape == (len(rows), 29, 6) and np.isfinite(raw).all()
    print(f"Loaded {len(raw)} training trajectories in canonical order.", flush=True)
    descriptor, floors = normalized_motion(raw)
    values = np.empty((len(rows), 32, 3, 6), np.float32)
    bounds = np.empty((len(rows), 2), np.int32)
    make_targets(descriptor, raw, refs, values, bounds)
    pos = np.minimum(np.arange(300)//10, 28)
    phases = ((pos[None,:] >= bounds[:, :1]).astype(np.uint8)
              + (pos[None,:] >= bounds[:, 1:2]).astype(np.uint8))
    assert np.isfinite(values).all() and (np.diff(phases.astype(np.int32), axis=1) >= 0).all()
    assert (bounds[:,0] >= MIN_WINDOW).all() and (np.diff(bounds, axis=1) >= MIN_WINDOW).all()
    assert (bounds[:,1] <= 29-MIN_WINDOW).all() and np.all(phases[:,0] == 0) and np.all(phases[:,-1] == 2)
    publish_array(OUT / "target_candidates.npy", values)
    publish_array(OUT / "phases.npy", phases)
    stamp.update({f"{k}_sha256":digest(OUT/f"{k}.npy") for k in outputs})
    stamp.update(raw_steps_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), minimum_window=MIN_WINDOW,
                 adaptive_cuts_fraction=float(np.any(bounds != [10,20], axis=1).mean()),
                 cut_position_quantiles=np.quantile(bounds,[.1,.5,.9],axis=0).tolist(),
                 group_speed_floors=floors, window_prior=WINDOW_PRIOR, warp_step_cost=WARP_STEP_COST,
                 time_prior=TIME_PRIOR, raw_target_units="normalized local xyz translation, local rotation vector radians",
                 token_mapping="pose with 0-based index i uses increment min(i,28); 10 tokens per pose")
    temp = ready.with_suffix(".tmp")
    temp.write_text(json.dumps(stamp, ensure_ascii=False, indent=2),encoding="utf-8")
    temp.replace(ready)
    print(json.dumps(stamp, indent=2), flush=True)


if __name__ == "__main__":
    main()
