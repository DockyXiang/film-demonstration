"""Generate three independent GenDoP reference costs per A or B-feedback shot."""
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from writer_lock import lock_writer

import numpy as np

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
OUT = HERE / "reference"
sys.path.insert(0, str(FULL))
import closedloop as cl
import evaluate_full as ev

REPEATS = 3
BATCH = 16
VERSION = "paired-win-baseline-v1"
CACHE_ERRORS = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile)


def reference_seed(clip, repeat):
    # Other training rollouts use uint32 seeds. Reserve a disjoint 63-bit range.
    key = f"{VERSION}/{repeat}/{clip}".encode("utf-8")
    bits = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return (1 << 62) | (bits & ((1 << 62) - 1))


def inputs():
    from pair_data import partition

    a, b, val = partition()
    rows = list(a) + list(b)
    ids = np.array([r["clip_id"] for r in rows])
    if len(set(ids)) != len(rows) or set(ids).intersection(r["clip_id"] for r in val):
        raise ValueError("The reference set must contain distinct A and B-feedback shots only")
    if any(row["split"] != s for s, group in (("A", a), ("B", b)) for row in group):
        raise ValueError("Unexpected training/feedback assignment")
    seeds = np.array([[reference_seed(k, j) for j in range(REPEATS)] for k in ids], dtype=np.int64)
    if len(np.unique(seeds)) != seeds.size:
        raise ValueError("Duplicated reference seed")
    contract = dict(version=VERSION, seed_namespace=VERSION, repeats=REPEATS, batch=BATCH,
                    shots=len(rows), A=len(a), B_feedback=len(b), weight=ev.BACKBONE,
                    manifest=ev.digest(ev.MANIFEST), codec=ev.july.CODEC, protocol="july",
                    geometry_token_offset=0, topk=10, invalid_cost=6.0,
                    reference="cached c2w (30 normalized poses); pilot.trajectory_cost",
                    clip_order_sha256=hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
                    seeds_sha256=hashlib.sha256(seeds.astype("<i8", copy=False).tobytes()).hexdigest())
    return rows, ids, seeds, contract


def checked(path, ids, seeds, contract_hash):
    with np.load(path, allow_pickle=False) as d:
        if str(d["contract_sha256"]) != contract_hash or not np.array_equal(d["ids"], ids):
            raise ValueError(f"Wrong reference shot order or contract in {path}")
        if not np.array_equal(d["seeds"], seeds):
            raise ValueError(f"Wrong reference seeds in {path}")
        costs, valid = d["costs"], d["valid"]
        if (costs.shape != seeds.shape or valid.shape != seeds.shape or valid.dtype != np.bool_
                or not np.isfinite(costs).all() or (costs < 0).any() or (costs[~valid] != 6).any()):
            raise ValueError(f"Invalid geometric costs in {path}")
        return costs, valid


def fingerprint(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode("utf-8")).hexdigest()


def load_costs():
    """Return the sealed reference bank only after checking data and split identity."""
    _, ids, seeds, contract = inputs()
    complete = json.loads((OUT / "complete.json").read_text(encoding="utf-8"))
    path = OUT / "costs.npz"
    if complete["contract"] != contract or complete["costs_sha256"] != ev.digest(path):
        raise ValueError("The completed reference bank does not match this experiment")
    costs, _ = checked(path, ids, seeds, fingerprint(contract))
    return dict(zip(ids.tolist(), costs.tolist()))


def sample(model, batch, seeds):
    ids = [r["clip_id"] for r in batch]
    prompts = [r["movement"] for r in batch]
    truth = []
    for key in ids:
        with np.load(cl.DATA / "features" / (key + ".npz"), allow_pickle=False) as data:
            truth.append(data["c2w"])
    costs = np.empty(seeds.shape, dtype=np.float64)
    valid = np.empty(seeds.shape, dtype=bool)
    for j in range(REPEATS):
        native = ev.july.rollout(model, prompts, seeds[:, j].tolist(), "july")
        for i, sequence in enumerate(native):
            cost, _, _, ok = cl.pilot.trajectory_cost(sequence, truth[i])
            costs[i, j], valid[i, j] = cost, bool(ok)
    return costs, valid


def run():
    rows, ids, seeds, contract = inputs()
    tag = fingerprint(contract)
    contract_path = OUT / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text(encoding="utf-8")) != contract:
        raise ValueError("The reference directory contains a different sampling protocol")
    cl.write_json(contract_path, contract)
    if (OUT / "complete.json").is_file():
        try:
            load_costs()
        except CACHE_ERRORS as error:
            print(f"Rebuilding the reference archive from the saved batches: {error}", flush=True)
        else:
            print("Reference bank is complete.", flush=True)
            return
    ev.weights("baseline")  # verify actual frozen checkpoint before collecting new samples
    model = None
    costs = np.empty(seeds.shape, dtype=np.float64)
    valid = np.empty(seeds.shape, dtype=bool)
    fresh = 0
    started = time.perf_counter()
    for start in range(0, len(rows), BATCH):
        end = min(start + BATCH, len(rows))
        sl = slice(start, end)
        path = OUT / "chunks" / f"{start:06d}.npz"
        try:
            costs[sl], valid[sl] = checked(path, ids[sl], seeds[sl], tag)
        except CACHE_ERRORS as error:
            if path.exists():
                print(f"Recomputing batch {start} after cache validation failed: {error}", flush=True)
            if model is None:
                model = ev.july.old.build_model(geometry_token_offset=0)
            costs[sl], valid[sl] = sample(model, rows[sl], seeds[sl])
            cl.atomic_npz(path, ids=ids[sl], seeds=seeds[sl], costs=costs[sl], valid=valid[sl], contract_sha256=tag)
            checked(path, ids[sl], seeds[sl], tag)
            fresh += (end - start) * REPEATS
        if start % (BATCH * 5) == 0 or end == len(rows):
            elapsed = time.perf_counter() - started
            progress = dict(stage="reference", shots=end, total_shots=len(rows), done=end * REPEATS,
                            total=seeds.size, new=fresh, seconds=round(elapsed, 3))
            cl.write_json(OUT / "progress.json", progress)
            print(f"reference {progress['done']}/{progress['total']} rollouts, {fresh} new ({elapsed:.1f}s)", flush=True)
    archive = OUT / "costs.npz"
    cl.atomic_npz(archive, ids=ids, seeds=seeds, costs=costs, valid=valid, contract_sha256=tag)
    checked(archive, ids, seeds, tag)
    cl.write_json(OUT / "complete.json",
                  dict(contract=contract, costs_sha256=ev.digest(archive), count=int(seeds.size),
                       invalid=int((~valid).sum()), mean_cost=float(costs.mean())))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "write.lock").open("a+b") as fp:
        if fp.seek(0, 2) == 0:
            fp.write(b"0")
            fp.flush()
        fp.seek(0)
        lock_writer(fp.fileno())
        run()
