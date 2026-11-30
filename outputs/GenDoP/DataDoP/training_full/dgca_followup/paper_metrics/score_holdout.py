"""Score held-out trajectories with the same four movement metrics as validate_pair."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
FOLLOWUP = OUT.parent
sys.path.insert(0, str(FOLLOWUP.parent / "paired_win"))
import validate_pair as val
from pair_data import partition
from metric_full import enc, encode_set

ev = val.ev
ARMS = ("baseline", "mix")
ROOT = val.ROOTS[0]


def load_arm(arm, ids, seeds, sources):
    if arm == "baseline":
        path = OUT / "baseline_native.npz"
        checkpoint = ev.BACKBONE
        if not path.is_file():
            raise FileNotFoundError(f"Run reproduce_baseline.py first: {path}")
    else:
        directory = FOLLOWUP / "validation" / arm
        path = directory / "results.npz"
        config = val.read(directory / "protocol.json")
        summary = val.read(directory / "summary.json")
        assert val.hash_json(config) == summary["protocol_sha256"]
        assert ev.digest(path) == summary["results_sha256"]
        assert config["alphas"] == [0.5] and config["backbone"] == ev.BACKBONE
        checkpoint = config["raw_checkpoint_sha256"]
    with np.load(path, allow_pickle=False) as record:
        assert np.array_equal(record["ids"], ids)
        if arm == "baseline":
            actual_seeds, lengths, native = (record[k] for k in ("seeds", "lengths", "native"))
        else:
            assert np.array_equal(record["sources"], sources)
            actual_seeds, lengths, native = (record[k][:, 0] for k in ("seeds", "lengths", "native"))
        assert np.array_equal(actual_seeds, seeds)
        assert native.shape == (len(ids), 301) and lengths.shape == (len(ids),)
        poses = {}
        for key, tokens, length in zip(ids, native, lengths, strict=True):
            assert 0 < length <= 301 and np.all(tokens[length:] == -1)
            raw = tokens[:length]
            assert ((raw >= 0) & (raw < 260)).all()
            poses[key] = ev.july.decode(raw, "july")
    print(arm, "decoded", dict(Counter(s for _, s in poses.values())), flush=True)
    return poses, checkpoint, ev.digest(path)


def main():
    _, _, held = partition()
    rows = sorted(held, key=lambda r: r["clip_id"])
    ids = [r["clip_id"] for r in rows]
    sources = [r["source_id"] for r in rows]
    assert len(ids) == len(set(ids)) == 1321
    seeds = [val.seed_for(ROOT, key) for key in ids]
    poses, checkpoints, files = {}, {}, {}
    for arm in (*ARMS[1:], "baseline"):
        poses[arm], checkpoints[arm], files[arm] = load_arm(arm, ids, seeds, sources)
    checkpoints = {arm: checkpoints[arm] for arm in ARMS}
    statuses = {key: {arm: poses[arm][key][1] for arm in ARMS} for key in ids}
    accepted = {"valid", "early_eos_or_wrong_length"}
    keep = [r for r in rows if set(statuses[r["clip_id"]].values()) <= accepted]
    assert len(keep) >= 20

    def get_pose(arm, key, checkpoint):
        assert checkpoint == checkpoints[arm]
        return poses[arm][key]

    methods, fallback = encode_set(keep, checkpoints, statuses, get_pose, ev.reference, OUT)
    result = dict(
        split="paired held-out B validation, source-disjoint from training and feedback",
        shots=len(rows), sources=len(set(sources)), scored_shots=len(keep),
        scored_sources=len({r["source_id"] for r in keep}), sample_root=ROOT,
        evaluator_seed=enc.RNG_SEED, model_sha256=enc.HASH, raw_checkpoints=checkpoints,
        adaptation_strength={arm: 0.5 for arm in ARMS[1:]}, generation_file_sha256=files,
        included_shot_ids_sha256=val.hash_json([r["clip_id"] for r in keep]),
        seeds_sha256=val.hash_json(seeds), fallback_counts=fallback,
        common_support_excluded=len(rows)-len(keep),
        excluded_ids_and_statuses={key:s for key,s in statuses.items() if not set(s.values()) <= accepted},
        status_counts={arm:dict(Counter(statuses[key][arm] for key in ids)) for arm in ARMS},
        protocol="Released Movement CLaTr; shared prediction noise, independent reference/text noise; 5 ordered coverage folds, k=3; 189-class weighted F1 on reconstructed motion; early EOS / wrong-length replaced by identity poses, other decode failures excluded jointly.",
        methods=methods)
    ev.save(OUT / "scores_mix.json", result)
    print(methods, flush=True)


if __name__ == "__main__":
    main()
