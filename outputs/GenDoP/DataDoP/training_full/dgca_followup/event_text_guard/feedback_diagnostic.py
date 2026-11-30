"""Replicate paired text and geometry scores on the historical B-feedback stage probe."""
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PROBE = OUT.parent / "paper_metrics/stage_probe"
sys.path.insert(0, str(PROBE))
import probe
from metric_full import CLaTrScore, enc

cal, ev, val = probe.cal, probe.ev, probe.val
ARMS = ("baseline", "round2")


def collect_poses(keys, seeds, expected_scores):
    truth = []
    for key in keys:
        with np.load(ev.DATA / "features" / (key + ".npz"), allow_pickle=False) as f:
            truth.append(f["c2w"])
    poses, costs = {}, {}
    for arm in ARMS:
        with np.load(PROBE / (arm + ".npz"), allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"], keys)
            np.testing.assert_array_equal(f["seeds"], seeds)
            decoded, measured = [], []
            for native, n, ref in zip(f["native"], f["lengths"], truth, strict=True):
                assert n == 301 and np.all(native[n:] == -1)
                pose, status = ev.july.decode(native[:n], "july")
                assert status == "valid"
                decoded.append(pose)
                measured.append(cal.metric(native[:n], ref, True))
            np.testing.assert_allclose(measured, f["costs"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(np.mean(measured), expected_scores[arm]["mean_geometry"], rtol=0, atol=1e-10)
            poses[arm], costs[arm] = np.stack(decoded), np.asarray(measured)
    return poses, costs


@torch.inference_mode()
def score_text(rows, poses, expected):
    torch.manual_seed(enc.RNG_SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("medium")
    model = enc.make_models()
    text_model = enc.load_clip_model(str(enc.PROJECT / "weights/clip/ViT-B-32.pt"), "cuda")
    generator = torch.Generator(device="cuda").manual_seed(enc.RNG_SEED)
    # The archived evaluation drew noise for text, the reference, and predictions in this order.
    noise = {k: torch.randn((len(rows), 256), generator=generator, device="cuda")
             for k in ("text", "reference", "prediction")}
    embeddings = {k: [] for k in ("text", *ARMS)}
    for start in range(0, len(rows), 32):
        sl = slice(start, start + 32)
        seq, mask = enc.text_features([r["movement"] for r in rows[sl]], text_model)
        mu, log_var = model["text_encoder"](seq, mask).unbind(1)
        embeddings["text"].append((mu + noise["text"][sl] * log_var.exp().sqrt()).cpu())
        for arm in ARMS:
            features = enc.motion_features(enc.interpolate(poses[arm][sl]))
            valid = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
            mu, log_var = model["traj_encoder"](features, valid).unbind(1)
            embeddings[arm].append((mu + noise["prediction"][sl] * log_var.exp().sqrt()).cpu())
    vectors = {k: torch.cat(parts) for k, parts in embeddings.items()}
    scores = {}
    for arm in ARMS:
        official = CLaTrScore()
        official.update(vectors[arm], vectors["text"])
        raw = (official.traj_feat[0] * official.text_feats[0]).sum(-1) * 100
        torch.testing.assert_close(raw.mean().clamp_min(0), official.compute())
        np.testing.assert_allclose(float(official.compute()), expected[arm]["clatr_clip"], rtol=2e-6, atol=1e-6)
        scores[arm] = raw.numpy().astype(np.float64)
    return scores


def main():
    cohort = cal.read(PROBE / "cohort.json")
    archive = cal.read(PROBE / "scores.json")
    rows, _ = probe.select_rows()
    keys = [r["clip_id"] for r in rows]
    seeds = [val.seed_for(probe.ROOT, key) for key in keys]
    sources = np.array([r["source_id"] for r in rows])
    assert keys == cohort["keys"] and seeds == cohort["seeds"]
    np.testing.assert_array_equal(sources, cohort["sources"])
    assert archive["cohort_sha256"] == val.hash_json(cohort)
    assert archive["evaluator_sha256"] == enc.HASH and archive["evaluator_seed"] == enc.RNG_SEED
    assert cohort["model_sha256"]["baseline"] == ev.BACKBONE
    assert cohort["model_sha256"]["round2"] == ev.digest(OUT.parent / "event/training/round2/models/adapter.pt")
    assert len(keys) == archive["common_scored"] == 256 and cohort["root"] == probe.ROOT
    poses, costs = collect_poses(keys, seeds, archive["methods"])
    scores = score_text(rows, poses, archive["methods"])
    gd = costs["round2"] - costs["baseline"]
    td = scores["round2"] - scores["baseline"]
    groups, labels = {}, np.full(len(rows), "", dtype=object)
    for gm, gmask in (("better", gd < 0), ("worse", gd > 0), ("tie", gd == 0)):
        for tm, tmask in (("better", td > 0), ("worse", td < 0), ("tie", td == 0)):
            mask = gmask & tmask
            name = f"geometry_{gm}_text_{tm}"
            groups[name] = dict(shots=int(mask.sum()), distinct_sources=int(len(set(sources[mask]))))
            labels[mask] = name
    assert all(labels) and sum(v["shots"] for v in groups.values()) == len(rows)
    report = dict(split="B_feedback, reused during training; in-sample feedback diagnostic",
                  generation_draws_per_shot=1, seed_root=probe.ROOT, strength=cohort["alpha"],
                  comparison="motion-aligned event round 2 versus frozen GenDoP",
                  text_score="100 times raw paired cosine; official score clamps after averaging the batch",
                  shots=len(rows), distinct_sources=len(set(sources)), groups=groups,
                  means={k: dict(geometry=float(costs[k].mean()), raw_text_score=float(scores[k].mean()),
                                 archived_clatr_clip=archive["methods"][k]["clatr_clip"]) for k in ARMS},
                  artifact_sha256={name: ev.digest(PROBE / name) for name in
                                   ("baseline.npz", "round2.npz", "scores.json", "cohort.json")},
                  evaluator_sha256=enc.HASH, evaluator_seed=enc.RNG_SEED,
                  clips=[dict(clip_id=k, source_id=r["source_id"], seed=s, group=label,
                              baseline_geometry=float(costs["baseline"][i]), event_geometry=float(costs["round2"][i]),
                              baseline_text=float(scores["baseline"][i]), event_text=float(scores["round2"][i]))
                         for i, (k, r, s, label) in enumerate(zip(keys, rows, seeds, labels, strict=True))])
    ev.save(OUT / "feedback_diagnostic.json", report)
    print(report["means"], groups, flush=True)


if __name__ == "__main__":
    main()
