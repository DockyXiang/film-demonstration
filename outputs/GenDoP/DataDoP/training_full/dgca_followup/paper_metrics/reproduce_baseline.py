"""Recover the first published-protocol baseline draw on the held-out B sources."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PAIR = OUT.parent.parent / "paired_win"
sys.path.insert(0, str(PAIR))
import validate_pair as val
from pair_data import partition


def main():
    ev = val.ev
    root = val.ROOTS[0]
    rows = sorted(partition()[2], key=lambda r: r["clip_id"])
    keys = [r["clip_id"] for r in rows]
    seeds = [val.seed_for(root, k) for k in keys]
    protocol = val.read(PAIR / "validation/protocol.json")
    assert protocol["split"] == "validation" and protocol["roots"][0] == root
    assert protocol["weights"]["baseline"] == ev.weights("baseline")[1]
    assert val.hash_json(rows) == protocol["cohort_sha256"]
    protocol_digest = val.hash_json(protocol)
    with np.load(OUT.parent / "validation/mix/results.npz", allow_pickle=False) as data:
        assert keys == data["ids"].tolist() and seeds == data["seeds"][:, 0].tolist()
        archived_costs = data["baseline"][:, 0].copy()
    model = ev.july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    n = len(keys)
    native = np.full((n, 301), -1, dtype=np.int16)
    lengths = np.zeros(n, dtype=np.int16)
    costs = np.empty(n, dtype=np.float64)
    statuses = Counter()
    for start in range(0, n, val.BATCH):
        sl = slice(start, min(start + val.BATCH, n))
        archive = val.read(PAIR / f"validation/batches/baseline/{root}/{start:06d}.json")
        assert archive["contract"] == protocol_digest and archive["arm"] == "baseline"
        assert archive["ids"] == keys[sl] and archive["seeds"] == seeds[sl]
        assert np.array_equal(archived_costs[sl], [r["cost"] for r in archive["records"]])
        seqs = ev.july.rollout(model, [r["movement"] for r in rows[sl]], seeds[sl], "july", None, None)
        for i, (key, seq, rec) in enumerate(zip(keys[sl], seqs, archive["records"], strict=True), start):
            pose, status = ev.july.decode(seq, "july")
            assert status == rec["status"], (key, status, rec["status"])
            if pose is None:
                cost = 6.0
            else:
                metrics = ev.july.old.geometry_metrics(pose, ev.reference(key)[::4])
                cost = metrics["position_ade"] + metrics["rotation_deg"] / 180
            assert abs(cost - rec["cost"]) <= 1e-10, (key, cost, rec["cost"])
            assert 0 < len(seq) <= 301
            native[i, :len(seq)] = seq
            lengths[i] = len(seq)
            statuses[status] += 1
            costs[i] = cost
        if start % (8 * val.BATCH) == 0 or sl.stop == n:
            print(f"{sl.stop}/{n} records verified", flush=True)
    temp = OUT / "baseline_native.partial.npz"
    np.savez_compressed(temp, ids=np.asarray(keys), seeds=np.asarray(seeds), native=native,
                        lengths=lengths, costs=costs, root=np.int64(root))
    temp.replace(OUT / "baseline_native.npz")
    summary = dict(shots=n, sample_root=root, batch=val.BATCH, backbone_sha256=ev.BACKBONE,
                   validation_contract=protocol_digest, statuses=dict(statuses),
                   max_absolute_cost_difference=float(np.max(np.abs(costs - archived_costs))),
                   exact_cost_matches=int(np.sum(costs == archived_costs)))
    ev.save(OUT / "baseline_reproduction.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
