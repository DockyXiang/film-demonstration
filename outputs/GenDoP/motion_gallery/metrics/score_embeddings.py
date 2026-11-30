"""Score GenDoP motion CLaTr embeddings with the released evaluation modules."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_paths import GENDOP_REPO

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
GENDOP = GENDOP_REPO
sys.path.insert(0, str(GENDOP / ".metricdeps"))
sys.path.insert(0, str(GENDOP / "evaluate/eval"))
from src.metrics.modules.clatr_score import CLaTrScore
from src.metrics.modules.fcd import FrechetCLaTrDistance
from src.metrics.modules.prdc import ManifoldMetrics


def similarity(text, generated):
    metric = CLaTrScore()
    metric.update(generated, text)
    group_score = float(metric.compute())
    cosines = torch.nn.functional.cosine_similarity(text, generated, dim=1) * 100
    # The release clips after averaging. A one-pair group is clipped on its own.
    torch.testing.assert_close(torch.tensor(group_score), cosines.mean().clamp_min(0))
    return group_score, cosines.clamp_min(0).tolist()


def feature_distance(real, generated):
    metric = FrechetCLaTrDistance(num_features=real.shape[1])
    metric.update(real, generated)
    observed = float(metric.compute())
    # Independent, stable low-rank expression for the covariance square-root trace.
    # This also checks the rank-deficient six-trajectory calculation.
    r, g = real.double(), generated.double()
    rm, gm = r.mean(dim=0), g.mean(dim=0)
    r = (r-rm) / np.sqrt(len(r)-1)
    g = (g-gm) / np.sqrt(len(g)-1)
    cross_trace = torch.linalg.svdvals(r @ g.T).sum()
    check = float((rm-gm).square().sum() + r.square().sum() + g.square().sum() - 2*cross_trace)
    if not np.isclose(observed, check, rtol=1.5e-3, atol=0.03):
        raise ArithmeticError(f"Released FCD {observed} differs from stable covariance calculation {check}")
    return observed, check


def coverage(real, generated, splits):
    metric = ManifoldMetrics(distance="euclidean")
    k = metric.manifold_k
    if len(real) == len(generated):
        metric.update(real, generated)
        observed = float(metric.compute(num_splits=splits)[3])
    else:
        # The released joint PRDC routine broadcasts its unrelated recall expression
        # assuming equal sizes. Apply its exact coverage expression to unequal sets.
        assert splits == 1
        radius = metric._compute_nn_distances(real, k)
        nearest = metric._compute_pairwise_distance(real, generated).min(dim=1).values
        observed = float((nearest < radius).double().mean())

    covered = []
    for r, g in zip(real.chunk(splits), generated.chunk(splits)):
        if len(r) <= k:
            raise ValueError("Reference chunk too small for the release's third-neighbor radius")
        r64, g64 = r.double(), g.double()
        distances = torch.cdist(r64, r64)
        distances.fill_diagonal_(float("inf"))
        radius = distances.kthvalue(k, dim=1).values
        covered.append((torch.cdist(r64, g64).min(dim=1).values < radius).double().mean().item())
    if not np.isclose(observed, np.mean(covered), atol=1e-7):
        raise ArithmeticError("Published coverage differs from independent pairwise check; inspect distance ties.")
    return observed


def compare(real, generated, text, splits):
    assert real.ndim == generated.ndim == text.ndim == 2
    assert generated.shape == text.shape and real.shape[1] == generated.shape[1]
    if not all(torch.isfinite(x).all() for x in (real, generated, text)):
        raise ValueError("CLaTr embeddings must be finite")
    if (generated.norm(dim=1)==0).any() or (text.norm(dim=1)==0).any():
        raise ValueError("Cosine similarity is undefined for a zero feature vector")
    clip, per_pair = similarity(text, generated)
    fid, fid64 = feature_distance(real, generated)
    return {"n_real":len(real), "n_generated":len(generated), "clatr_clip":clip,
            "coverage":coverage(real, generated, splits), "coverage_k":3, "coverage_splits":splits,
            "clatr_fid":fid, "stable_fid_verification":fid64}, per_pair


def scores(path):
    with np.load(path, allow_pickle=False) as arrays:
        data = {k:torch.from_numpy(np.array(arrays[k], dtype=np.float32)) for k in
                ("gallery_text", "gallery_template", "gallery_baseline", "gallery_adapted",
                 "test_text", "test_reference", "test_baseline", "test_adapted")}
    gallery = json.loads((HERE.parent / "data.json").read_text("utf-8-sig"))
    cases = [c["id"] for c in gallery["cases"]]
    assert len(cases) == len(data["gallery_template"]) == 6
    assert len(data["test_reference"]) == 200
    result = dict(gallery_by_prompt={}, gallery_vs_templates={}, gallery_vs_t200={}, test200={},
                  protocol=dict(model="published GenDoP CLaTr Motion evaluation weights",
                      clatr_clip="100 times mean cosine in released latent space, clamped at zero after aggregation",
                      gallery_per_prompt="CLaTrScore on each single text + trajectory pair separately; the mean of clipped scores need not equal the reported group score",
                      gallery_templates="Six explicitly constructed movement templates, not original-video trajectories",
                      gallery_coverage="One unsplit pool, k=3; default five-way split invalid for six generated trajectories",
                      test200_coverage="Official default five chunks of 40 in manifest order; mean of chunk coverage, k=3",
                      fid="Published full-set FrechetCLaTrDistance; six-sample estimates have covariance rank at most five",
                      aggregate="Grouping differs across gallery and test; compare policies within the same block"))
    for arm in ("baseline", "adapted"):
        group, per = compare(data["gallery_template"], data["gallery_"+arm], data["gallery_text"], 1)
        result["gallery_vs_templates"][arm] = group
        result["gallery_vs_t200"][arm], _ = compare(data["test_reference"], data["gallery_"+arm], data["gallery_text"], 1)
        result["test200"][arm], _ = compare(data["test_reference"], data["test_"+arm], data["test_text"], 5)
        for key, val in zip(cases, per):
            result["gallery_by_prompt"].setdefault(key, {})[arm] = val
    return result


def self_test():
    gen = torch.Generator().manual_seed(456)
    fake = torch.randn(30, 12, generator=gen)
    real = torch.randn(30, 12, generator=gen)
    text = torch.randn(30, 12, generator=gen)
    for reference, candidate, target, splits in ((real, fake, text, 5), (real[:6], fake[:6], text[:6], 1),
                                                (real, fake[:6], text[:6], 1)):
        compare(reference, candidate, target, splits)
    assert coverage(real[:6], real[:6], 1) == 1
    assert abs(feature_distance(real[:6], real[:6])[0]) < .01
    assert similarity(torch.eye(2), -torch.eye(2))[0] == 0
    print("Passed released metric and independent distance checks at equal and unequal sample counts.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.self_test:
        self_test()
    else:
        result = scores(HERE / "embeddings.npz")
        tmp = HERE / "embedding_scores.tmp"
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        tmp.replace(HERE / "embedding_scores.json")
        print(json.dumps(result, ensure_ascii=False, indent=2))
