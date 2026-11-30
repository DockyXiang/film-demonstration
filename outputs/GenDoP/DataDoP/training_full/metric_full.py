"""Batched released Movement CLaTr evaluation on the exact common T rollout set."""
import csv
import sys

import numpy as np
import torch

import evaluate_full as ev

sys.path.insert(0, str(ev.METRIC_DIR))
import encode_official as enc
from score_embeddings import CLaTrScore, FrechetCLaTrDistance, ManifoldMetrics
from tag_scores import CaptionMetrics, segments, f1


def scores(reference, text, ref_tags, latent, predicted_tags):
    clip = CLaTrScore()
    clip.update(latent, text)
    fid = FrechetCLaTrDistance(num_features=latent.size(1))
    fid.update(reference, latent)
    manifold = ManifoldMetrics(distance="euclidean")
    manifold.update(reference, latent)
    return dict(f1=f1(predicted_tags, ref_tags), clatr_clip=float(clip.compute()),
                clatr_fid=float(fid.compute()), coverage=float(manifold.compute(num_splits=5)[3]))


def encoded_motion(cameras, noise, model, tagger):
    if cameras.shape[1] == 30:
        cameras = enc.interpolate(cameras)
    features = enc.motion_features(cameras)
    mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
    mu, logvar = model["traj_encoder"](features, mask).unbind(1)
    z = mu + noise * logvar.exp().pow(.5)
    matrices = enc.motion_matrices(model["traj_decoder"](z, mask)).cpu().numpy()
    if not np.isfinite(matrices).all() or not torch.isfinite(z).all():
        raise ValueError("Non-finite Movement CLaTr output")
    return z.cpu(), segments(tagger, matrices)


@torch.inference_mode()
def encode_set(rows, fingerprints, status, pred_reader, raw_reader, output):
    torch.manual_seed(enc.RNG_SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("medium")
    model = enc.make_models()
    text_model = enc.load_clip_model(str(enc.WEIGHT_ROOT/"clip/ViT-B-32.pt"), "cuda")
    tagger = CaptionMetrics(189)
    rng = torch.Generator(device="cuda").manual_seed(enc.RNG_SEED)
    noise = {name: torch.randn((len(rows), 256), generator=rng, device="cuda") for name in ("text","reference","prediction")}
    latent = {k: [] for k in ("text", "reference", *fingerprints)}
    labels = {k: [] for k in ("reference", *fingerprints)}
    fallback_counts = {k:0 for k in fingerprints}
    progress_file = "four_progress.json" if tuple(fingerprints) == ev.ARMS else "selector_vs_baseline_progress.json"
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        sl = slice(i,i+len(batch))
        seq, mask = enc.text_features([r["movement"] for r in batch], text_model)
        mu, logvar = model["text_encoder"](seq, mask).unbind(1)
        latent["text"].append((mu + noise["text"][sl] * logvar.exp().pow(.5)).cpu())
        for arm in labels:
            cameras = []
            for r in batch:
                key = r["clip_id"]
                if arm == "reference":
                    pose = raw_reader(key)
                else:
                    pose, reason = pred_reader(arm, key, fingerprints[arm])
                    assert status[key][arm] == reason
                    if reason == "early_eos_or_wrong_length":
                        pose = np.tile(np.eye(4), (30,1,1))
                        fallback_counts[arm] += 1
                    elif pose is None:
                        raise ValueError(f"Unexpected unscorable pose {key}/{arm}/{reason}")
                cameras.append(pose)
            z, tags = encoded_motion(np.stack(cameras), noise["reference" if arm=="reference" else "prediction"][sl], model, tagger)
            latent[arm].append(z)
            labels[arm].extend(tags)
        if i % 128 == 0 or i+len(batch)==len(rows):
            ev.save(output / progress_file, dict(done=i+len(batch), total=len(rows)))
            print("CLaTr", i+len(batch), "/", len(rows), flush=True)
    torch.set_float32_matmul_precision("highest")
    concat = {k:torch.cat(v) for k,v in latent.items()}
    assert all(x.isfinite().all() for x in concat.values())
    methods = {arm:scores(concat["reference"], concat["text"], labels["reference"], concat[arm], labels[arm]) for arm in fingerprints}
    assert np.isfinite(np.array([list(m.values()) for m in methods.values()])).all()
    return methods, fallback_counts


def official_metrics(rows, fingerprints, per_clip_file="per_clip.csv"):
    status = {r["clip_id"]:{} for r in rows}
    with (ev.OUT / per_clip_file).open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            status[r["clip_id"]][r["arm"]] = r["status"]
    assert all(set(s) == set(fingerprints) for s in status.values())
    accepted = {"valid", "early_eos_or_wrong_length"}
    keep = [r for r in rows if all(s in accepted for s in status[r["clip_id"]].values())]
    assert len(keep) >= 20
    methods, fallbacks = encode_set(keep, fingerprints, status, ev.read_pred, ev.reference, ev.OUT)
    return dict(scored_shots=len(keep), common_support_excluded=len(rows)-len(keep),
                excluded_ids_and_statuses={k:v for k,v in status.items() if not set(v.values())<=accepted},
                fallback_counts=fallbacks, methods=methods, model_sha256=enc.HASH, evaluator_seed=enc.RNG_SEED,
                protocol="Official Motion CLaTr, stochastic latent, common prediction noise, independent reference and text noise. Five chunks in sorted repeated-source test-manifest order, k=3; reconstructed pose tags weighted F1.")
