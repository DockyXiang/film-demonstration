"""Run the official GenDoP motion tagger and weighted F1 on paired CLaTr reconstructions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_paths import GENDOP_REPO

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = GENDOP_REPO
sys.path[:0] = [str(REPO / ".metricdeps"), str(REPO / "evaluate" / "eval"), str(REPO)]
from src.metrics.modules.caption import (
    ANG_INDEX_TO_PATTERN, CAM_INDEX_TO_PATTERN, CaptionMetrics, find_consecutive_chunks
)
from torchmetrics.functional import f1_score

ARMS = ("baseline", "adapted")


def as_tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def segments(tagger, matrices, mask=None):
    result = []
    for i, path in enumerate(matrices):
        if mask is not None:
            path = path[np.asarray(mask[i],dtype=bool)]
        assert len(path) == 120
        labels = tagger.segment_camera_trajectories(as_tensor(path))
        assert labels.shape == (119,) and ((labels >= 0) & (labels < 189)).all()
        result.append(labels)
    return result


def f1(pred, ref):
    return float(f1_score(torch.cat(pred), torch.cat(ref), task="multiclass", num_classes=189,
                          average="weighted", zero_division=0))


def chunks(seq):
    return [{"tag":tag, "translation":CAM_INDEX_TO_PATTERN[tag//7],
             "rotation":ANG_INDEX_TO_PATTERN[tag%7], "intervals":end-start+1}
            for tag,start,end in find_consecutive_chunks(seq.tolist())]


def official_prediction_matrices(x):
    from core.utils import sample_from_dense_cameras
    # eval.py pose_normalize exports the unscaled camera_pose at times 0..119/120.
    # The scaled c2ws array is used for drawing a PNG, separately from the JSON.
    out = []
    for path in x:
        keyframes = as_tensor(path)[:, :3].reshape(1, 30, 12)
        rows = [sample_from_dense_cameras(keyframes, torch.full((1,1), i/120))[0]
                for i in range(120)]
        interpolated = torch.cat(rows).reshape(120,3,4)
        p = torch.eye(4).repeat(120,1,1)
        p[:, :3] = interpolated
        out.append((torch.inverse(p[:1])@p).numpy())
    return np.stack(out)


def gallery(tagger, keys, refs, outputs):
    labels = segments(tagger, refs)
    arms = {a:segments(tagger, outputs[a]) for a in ARMS}
    cases = {}
    for i, key in enumerate(keys):
        cases[str(key)] = dict(reference_chunks=chunks(labels[i]),
            arms={a:dict(f1=f1(arms[a][i:i+1],labels[i:i+1]), chunks=chunks(arms[a][i])) for a in ARMS})
    return dict(cases=cases, pooled={a:f1(arms[a],labels) for a in ARMS})


def verify_official(tagger, pred, ref, expected):
    official = CaptionMetrics(189)
    pr = as_tensor(pred)
    target = as_tensor(ref)
    official.update(pr, target, torch.ones(pr.shape[:2],dtype=torch.bool))
    np.testing.assert_allclose(official.compute()[2].item(), expected, atol=1e-7)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-check", action="store_true", help="Check gallery direct-geometry tags before CLaTr evaluation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tagger = CaptionMetrics(189)
    with np.load(HERE / "inputs.npz") as data:
        keys = data["gallery_ids"].tolist()
        templates = data["gallery_template"]
        raw_outputs = {a:official_prediction_matrices(data[f"gallery_{a}"]) for a in ARMS}
    raw = gallery(tagger, keys, templates, raw_outputs)
    expected = {"pan_right":[4],"tilt_up":[1],"dolly_return":[14,7],
                "orbit":[130],"roll":[6],"truck_right":[63]}
    for key in keys:
        assert [p["tag"] for p in raw["cases"][key]["reference_chunks"]] == expected[key]
    verify_official(tagger, raw_outputs["adapted"][:1], templates[:1], raw["cases"][keys[0]]["arms"]["adapted"]["f1"])
    save(HERE / "gallery_raw_tag_diagnostic.json", raw)
    if args.raw_check:
        print(raw["pooled"])
        return
    embfile = HERE / "embeddings.npz"
    with np.load(embfile) as enc:
        refs = enc["gallery_template_matrices"]
        outputs = {a:enc[f"gallery_{a}_matrices"] for a in ARMS}
        recon_gallery = gallery(tagger, keys, refs, outputs)
        verify_official(tagger, outputs["baseline"], refs, recon_gallery["pooled"]["baseline"])
        gt = enc["test_reference_matrices"]
        assert len(gt) == 200
        mask = enc["test_mask"]
        assert mask.shape == gt.shape[:2] == (200,120) and mask.all()
        test_ref = segments(tagger, gt, mask)
        test = {}
        for a in ARMS:
            preds = enc[f"test_{a}_matrices"]
            labels = segments(tagger, preds, mask)
            score = f1(labels,test_ref)
            verify_official(tagger,preds[:2],gt[:2],f1(labels[:2],test_ref[:2]))
            test[a] = score
    result = dict(metric="Official weighted multiclass F1 of joint translation x rotation tags on CLaTr motion-reconstructed matrices",
                  official_module_sha256=hashlib.sha256((REPO/"evaluate/eval/src/metrics/modules/caption.py").read_bytes()).hexdigest(),
                  frames=120, intervals_per_shot=119, classes=189, reference_gallery="illustrative hand-specified ideal transforms; NOT recorded paired DataDoP ground truth",
                  gallery=recon_gallery, test200=test, test_intervals=200*119,
                  raw_geometry_diagnostic="gallery_raw_tag_diagnostic.json")
    save(HERE / "tags.json", result)
    print("gallery", recon_gallery["pooled"], "test200", test, flush=True)


if __name__ == "__main__":
    main()
