"""Score the paired T200, generation root 20261123, with the saved Movement CLaTr protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
PREVIOUS = PILOT.parent / "motion_gallery/metrics"
RESULTS = ROOT / "evaluation/four_metrics"
SEED = 20261123
ARMS = ("plain", "uniform", "selector")
sys.path.insert(0, str(PREVIOUS))
import encode_official as encoder
from score_embeddings import compare
from tag_scores import CaptionMetrics, f1, segments
sys.path.insert(0, str(PILOT / "aligned/scripts"))
from evaluate_aligned import decode, CODEC


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def manifest_ids():
    path = PILOT / "data/manifest.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "08376a40462ca8a14add7f1a2a1d1f2db591054c95448cbc0c28d08cdfa76142"
    with path.open(encoding="utf-8-sig", newline="") as f:
        keys = sorted(r["clip_id"] for r in csv.DictReader(f) if r["split"] == "T")
    assert len(keys) == len(set(keys)) == 200
    return keys


def collect(arm, keys):
    if arm == "selector":
        folder = PILOT / "closedloop/evaluation_calibrated/rollouts/closedloop"
    else:
        folder = ROOT / "evaluation" / str(SEED) / "rollouts" / arm
    actual = {p.relative_to(folder).as_posix()[:-4] for p in folder.rglob("*.npz")}
    if actual != set(keys):
        raise ValueError(f"{arm} rollout set has {len(actual)} members; expected the fixed T200")
    poses, fingerprints, fallback = [], set(), []
    for key in keys:
        with np.load(folder / (key + ".npz")) as pack:
            seed = int.from_bytes(hashlib.sha256(f"{SEED}/{key}".encode()).digest()[:4], "little")
            assert int(pack["seed"]) == seed and str(pack["codec"]) == CODEC and str(pack["protocol"]) == "july"
            fingerprints.add(str(pack["checkpoint_sha256"]))
            pose, status = decode(pack["native_ids"], "july")
            assert str(pack["status"]) == status
            if status == "valid":
                np.testing.assert_allclose(pose, pack["normalized_c2w"], atol=1e-6)
            elif status == "early_eos_or_wrong_length":
                # Official eval.py's short-token fallback is a stationary identity camera.
                pose = np.broadcast_to(np.eye(4), (30, 4, 4)).copy()
                fallback.append(key)
            else:
                raise ValueError(f"Cannot score {key} as an official exported camera: {status}")
            poses.append(pose)
    assert len(fingerprints) == 1
    return np.array(poses), fingerprints.pop(), fallback


def prediction_noise():
    # The original reference run drew the 6-prompt gallery first, then T200. Restore
    # the predictor's exact CUDA random numbers using the original five preceding draws.
    rng = torch.Generator(device="cuda").manual_seed(encoder.RNG_SEED)
    for size in (6, 6, 6, 200, 200):
        torch.randn(size, 256, generator=rng, device="cuda")
    return torch.randn(200, 256, generator=rng, device="cuda")


@torch.inference_mode()
def encode(poses, model, noise):
    features = encoder.motion_features(encoder.interpolate(poses))
    mask = torch.ones(len(poses), 120, dtype=torch.bool, device="cuda")
    z, matrices = [], []
    for i in range(0, len(features), 32):
        sl = slice(i, i+32)
        mean, logvar = model["traj_encoder"](features[sl], mask[sl]).unbind(1)
        sample = mean + noise[sl] * logvar.exp().pow(.5)
        recon = model["traj_decoder"](sample, mask[sl])
        z.append(sample.cpu().numpy())
        matrices.append(encoder.motion_matrices(recon).cpu().numpy())
    return np.concatenate(z), np.concatenate(matrices)


def run(arms):
    torch.manual_seed(encoder.RNG_SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    keys = manifest_ids()
    with np.load(PREVIOUS / "embeddings.npz") as prior:
        assert prior["test_ids"].tolist() == keys
        assert prior["test_mask"].shape == (200,120) and prior["test_mask"].all()
        reference, text = [torch.from_numpy(prior["test_"+k]) for k in ("reference","text")]
        prior_z, prior_matrices = prior["test_adapted"], prior["test_adapted_matrices"]
        ref_matrices = prior["test_reference_matrices"]
    tagger = CaptionMetrics(189)
    ref_tags = segments(tagger, ref_matrices)
    model = encoder.make_models()
    noise = prediction_noise()
    for arm in arms:
        cams, fingerprint, fallback = collect(arm, keys)
        torch.set_float32_matmul_precision("medium")
        z, matrices = encode(cams, model, noise)
        torch.set_float32_matmul_precision("highest")
        if arm == "selector":
            np.testing.assert_allclose(z, prior_z, atol=5e-6, rtol=1e-6)
            np.testing.assert_allclose(matrices, prior_matrices, atol=5e-6, rtol=1e-6)
        metrics, _ = compare(reference, torch.from_numpy(z), text, 5)
        metrics["f1"] = f1(segments(tagger, matrices), ref_tags)
        record = dict(generation_root=SEED, arm=arm, checkpoint_sha256=fingerprint,
                      attempted=200, valid=200-len(fallback), stationary_fallback_ids=fallback,
                      coverage_chunks=5, weighted_f1_intervals=200*119, scores=metrics)
        if arm == "selector":
            baseline = read(PREVIOUS / "embedding_scores.json")["test200"]["adapted"]
            for k in ("clatr_clip", "coverage", "clatr_fid"):
                np.testing.assert_allclose(metrics[k], baseline[k], atol=3e-5)
            np.testing.assert_allclose(metrics["f1"], read(PREVIOUS / "tags.json")["test200"]["adapted"], atol=1e-7)
            record["previous_max_abs_errors"] = {"latent":float(np.max(np.abs(z-prior_z))),
                                                 "reconstructed_matrix":float(np.max(np.abs(matrices-prior_matrices)))}
        write(RESULTS / f"{arm}.json", record)
        print(arm, json.dumps(metrics), flush=True)
    if all((RESULTS / f"{arm}.json").is_file() for arm in ARMS):
        summary = dict(generation_root=SEED, evaluation_model_sha256=encoder.HASH,
                       evaluation_seed=encoder.RNG_SEED, strength=.5, arm_order=ARMS,
                       test_reference="120 original film poses per shot, manifest-ordered, paired",
                       metric_reference_cache_sha256=hashlib.sha256((PREVIOUS/"embeddings.npz").read_bytes()).hexdigest(),
                       scoring="Default sampled Motion CLaTr, same predictive noise across arms, official F1 on reconstructed poses, coverage in five equal chunks (k=3).",
                       arms={arm:read(RESULTS / f"{arm}.json") for arm in ARMS})
        write(RESULTS / "summary.json", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    run(ap.parse_args().arms)
