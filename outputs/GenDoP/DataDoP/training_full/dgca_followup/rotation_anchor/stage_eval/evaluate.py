"""Select one rotation-anchor checkpoint on the locked 256-shot feedback cohort."""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parent
OLD = EXPERIMENT.parent / "paper_metrics/stage_probe"
sys.path.insert(0, str(OLD))
import probe

ev, cl, cal = probe.ev, probe.cl, probe.cal
STAGES = ("warmup", "round1", "round2")
SIGNS = {"f1": 1, "clatr_clip": 1, "coverage": 1, "clatr_fid": -1}
RULE = ("Among the three new checkpoints, maximize the count of the four published "
        "metrics strictly better than the frozen baseline; break ties by more per-shot "
        "strict geometry wins, lower CLaTr-FID, then earlier training stage.")


def checkpoint(stage):
    if stage == "warmup":
        path = EXPERIMENT / "warmup/models/selector.pt"
        expected = cal.read(EXPERIMENT / "warmup/logs/selector.json")["checkpoint_sha256"]
    else:
        folder = EXPERIMENT / "training" / stage
        path = folder / "models/adapter.pt"
        expected = cal.read(folder / "training.json")["outputs"]["adapter.pt"]
    if ev.digest(path) != expected:
        raise ValueError(f"New checkpoint lineage mismatch for {stage}")
    return path, expected


def prepare():
    rows, _ = probe.select_rows()
    keys = [r["clip_id"] for r in rows]
    reference = cal.read(OLD / "cohort.json")
    prior = cal.read(OLD / "scores.json")
    seeds = [probe.val.seed_for(probe.ROOT, k) for k in keys]
    assert len(keys) == len(set(keys)) == prior["shots"] == 256
    assert keys == reference["keys"] and seeds == reference["seeds"]
    assert reference["sources"] == [r["source_id"] for r in rows]
    assert len(set(reference["sources"])) == prior["sources"] == 206
    assert reference["root"] == probe.ROOT and reference["alpha"] == probe.ALPHA == 0.5
    assert reference["model_sha256"]["baseline"] == ev.BACKBONE
    assert ev.digest(ev.MANIFEST) == reference["manifest_sha256"]
    assert probe.val.hash_json(reference) == prior["cohort_sha256"]
    assert prior["evaluator_seed"] == probe.enc.RNG_SEED and prior["evaluator_sha256"] == probe.enc.HASH
    controls = ("baseline", *STAGES)
    config = dict(version=1, split="B_feedback", shots=len(rows), sources=206,
                  keys_sha256=probe.val.hash_json(keys), seeds_sha256=probe.val.hash_json(seeds),
                  original_cohort_sha256=prior["cohort_sha256"], sample_root=probe.ROOT,
                  alpha=probe.ALPHA, batch=cal.BATCH, cohort_selection=probe.SALT,
                  control_file_sha256={name: ev.digest(OLD / f"{name}.npz") for name in controls},
                  control_checkpoints=reference["model_sha256"], backbone=ev.BACKBONE,
                  evaluator_sha256=probe.enc.HASH, evaluator_seed=probe.enc.RNG_SEED,
                  stages=list(STAGES), metric_direction=SIGNS, selection_rule=RULE,
                  geometry_win="New cost strictly below frozen-baseline cost, one fixed draw per shot",
                  invalid_policy="Historic four-metric common support, early EOS or wrong length uses identity; all shots count in geometry, invalid costs 6.")
    path = OUT / "protocol.json"
    if path.exists():
        if config != cal.read(path):
            raise ValueError(f"Protocol or historical controls changed: {path}")
    else:
        ev.save(path, config)
    return rows, keys, seeds, config


def read_rollout(path, keys, seeds, new_hash=None, protocol_hash=None):
    with np.load(path, allow_pickle=False) as d:
        assert d["ids"].tolist() == keys and d["seeds"].tolist() == seeds
        if new_hash is not None:
            assert str(d["checkpoint_sha256"]) == new_hash and str(d["protocol_sha256"]) == protocol_hash
        tokens, lengths, costs = [d[k] for k in ("native","lengths","costs")]
    assert tokens.shape == (len(keys), 301) and lengths.shape == costs.shape == (len(keys),)
    assert np.isfinite(costs).all()
    poses = {}
    for k, seq, length in zip(keys, tokens, lengths, strict=True):
        assert 0 < length <= 301 and (seq[int(length):] == -1).all()
        raw = seq[:int(length)]
        assert ((raw >= 0) & (raw < 260)).all()
        poses[k] = ev.july.decode(raw, "july")
    return poses, costs


def generate(stages, rows, keys, seeds, config):
    fingerprint = probe.val.hash_json(config)
    model, images, truth = None, None, []
    for stage in stages:
        raw, expected = checkpoint(stage)
        output = OUT / f"{stage}.npz"
        if output.is_file():
            read_rollout(output, keys, seeds, expected, fingerprint)
            continue
        if model is None:
            assert ev.weights("baseline")[1] == ev.BACKBONE
            model = ev.july.old.build_model(geometry_token_offset=0)
            assert not any(p.requires_grad for p in model.parameters())
            visual = []
            for k in keys:
                with np.load(ev.DATA / "features" / (k + ".npz"), allow_pickle=False) as feature:
                    truth.append(feature["c2w"])
                    visual.append(feature["visual"])
            images = torch.from_numpy(np.stack(visual)).cuda()
        src = ev.july.load_adapter(raw).eval()
        adapter = cl.scaled_adapter(src, probe.ALPHA).eval()
        cl.check_scaling(src, adapter, probe.ALPHA)
        adapter = adapter.requires_grad_(False).cuda()
        tokens = np.full((len(rows), 301), -1, np.int16)
        lengths = np.empty(len(rows), np.int16)
        costs = np.empty(len(rows), np.float64)
        for i in range(0, len(rows), cal.BATCH):
            sl = slice(i, i + cal.BATCH)
            seqs = ev.july.rollout(model, [r["movement"] for r in rows[sl]], seeds[sl],
                                   "july", adapter, images[sl])
            for j, seq in enumerate(seqs, i):
                tokens[j,:len(seq)], lengths[j] = seq, len(seq)
                costs[j] = cal.metric(seq, truth[j], True)
        cl.atomic_npz(output, ids=keys, seeds=seeds, native=tokens, lengths=lengths, costs=costs,
                      checkpoint_sha256=expected, protocol_sha256=fingerprint)
        print(f"{stage}: saved {len(rows)} rollouts, mean geometry {costs.mean():.6f}", flush=True)
        del adapter


def export_half(raw, destination, round2_reference=None):
    # The existing exporter reloads the saved model, checks every parameter,
    # and compares its output on fixed inputs with 0.5 times the raw residual.
    assert probe.ALPHA == 0.5
    cl.finish_half(raw, destination, "rotation_anchor")
    payload = torch.load(destination, weights_only=True, map_location="cpu")
    assert payload["residual_strength"] == probe.ALPHA and payload["source_sha256"] == ev.digest(raw)
    if round2_reference is not None:
        reference = torch.load(round2_reference, weights_only=True, map_location="cpu")
        assert reference["residual_strength"] == probe.ALPHA and reference["source_sha256"] == payload["source_sha256"]
        assert payload["state_dict"].keys() == reference["state_dict"].keys()
        assert all(torch.equal(v, reference["state_dict"][k]) for k, v in payload["state_dict"].items())
    return ev.digest(destination)


def score(rows, keys, seeds, config):
    fingerprint = probe.val.hash_json(config)
    hashes = {"baseline": ev.BACKBONE, **{"event_" + s: config["control_checkpoints"][s] for s in STAGES}}
    files = {"baseline": OLD / "baseline.npz", **{"event_" + s: OLD / f"{s}.npz" for s in STAGES}}
    for stage in STAGES:
        _, hashes[stage] = checkpoint(stage)
        files[stage] = OUT / f"{stage}.npz"
    poses, costs = {}, {}
    for arm, path in files.items():
        poses[arm], costs[arm] = read_rollout(path, keys, seeds,
                                              hashes[arm] if arm in STAGES else None, fingerprint)
    status = {k: {arm: poses[arm][k][1] for arm in hashes} for k in keys}
    keep = [r for r in rows if set(status[r["clip_id"]].values()) <= {"valid", "early_eos_or_wrong_length"}]
    assert len(keep) >= 20
    def reader(arm, k, expected):
        assert expected == hashes[arm]
        return poses[arm][k]
    four, fallback = probe.encode_set(keep, hashes, status, reader, ev.reference, OUT)
    prior = cal.read(OLD / "scores.json")
    if len(keep) == prior["common_scored"]:
        for old_arm in ("baseline", *STAGES):
            arm = old_arm if old_arm == "baseline" else "event_" + old_arm
            for metric in SIGNS:
                np.testing.assert_allclose(four[arm][metric], prior["methods"][old_arm][metric],
                                           rtol=2e-6, atol=1e-6)
    methods = {}
    for arm, values in four.items():
        improved = [m for m, sign in SIGNS.items() if sign * (values[m] - four["baseline"][m]) > 0]
        wins = int((costs[arm] < costs["baseline"]).sum())
        turns = [probe.angle(pose) for pose, _ in poses[arm].values() if pose is not None]
        methods[arm] = dict(**values, metrics_strictly_better=improved, count_better=len(improved),
                            strict_geometry_wins=wins, strict_geometry_win_fraction=wins / len(keys),
                            mean_geometry=float(costs[arm].mean()), mean_generated_turn_deg=float(np.mean(turns)),
                            valid_for_turn=len(turns))
    winner = min(STAGES, key=lambda s: (-methods[s]["count_better"], -methods[s]["strict_geometry_wins"],
                                         methods[s]["clatr_fid"], STAGES.index(s)))
    out = OUT / "scores.json"
    ev.save(out, dict(protocol_sha256=fingerprint, shots=len(keys), common_scored=len(keep),
                      included_sha256=probe.val.hash_json([r["clip_id"] for r in keep]),
                      excluded={k:s for k,s in status.items() if not set(s.values()) <= {"valid","early_eos_or_wrong_length"}},
                      status_counts={a: dict(Counter(v[1] for v in poses[a].values())) for a in poses},
                      fallback=fallback, weights_sha256=hashes, methods=methods,
                      sample_root=probe.ROOT, reference_mean_turn_deg=prior["reference_mean_turn_deg"]))
    raw, hash_value = checkpoint(winner)
    deployed = OUT / "selected_adapter_alpha05.pt"
    deployment_sha = export_half(raw, deployed, EXPERIMENT / "training/models/half.pt" if winner == "round2" else None)
    ev.save(OUT / "selection.json", dict(selected_stage=winner, checkpoint=str(raw), checkpoint_sha256=hash_value,
                                         deployment_checkpoint=str(deployed), deployment_checkpoint_sha256=deployment_sha,
                                         alpha=probe.ALPHA, rule=RULE, feedback_scores_sha256=ev.digest(out),
                                         protocol_sha256=fingerprint))
    print(f"Selected {winner} from B_feedback: {methods[winner]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "generate", "score", "run"])
    parser.add_argument("--stage", nargs="+", choices=STAGES, default=list(STAGES))
    args = parser.parse_args()
    cohort = prepare()
    if args.mode == "prepare":
        for name in ("baseline", *STAGES):
            read_rollout(OLD / f"{name}.npz", cohort[1], cohort[2])
        print("Verified feedback cohort and all four control rollout archives on CPU.", flush=True)
    if args.mode in ("generate", "run"):
        generate(args.stage, *cohort)
    if args.mode in ("score", "run"):
        torch.cuda.empty_cache()
        score(*cohort)
