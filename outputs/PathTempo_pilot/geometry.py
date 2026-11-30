"""No-training Path–Tempo positive control using original DataDoP camera poses."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from path_tempo_inputs import MANIFEST, SHOTS, read_manifest


HERE = Path(__file__).resolve().parent
SEED = 20261130
COUNT = 48
TIME = np.linspace(0, 1, 121)
GEOMETRY_GRID = np.linspace(0, 1, 241)


def traveled(position, rotation):
    dp = np.linalg.norm(np.diff(position, axis=0), axis=1)
    dr = (rotation[:-1].inv() * rotation[1:]).magnitude()
    return dp, dr


def progress(position, rotation, scales):
    dp, dr = traveled(position, rotation)
    ds = dp / scales[0] + dr / scales[1]
    s = np.r_[0, np.cumsum(ds)]
    return s / s[-1]


def on_path(s, position, rotation, samples):
    # Repeated identical poses add no distance and are equivalent at these knots.
    keep = np.r_[True, np.diff(s) > 0]
    knots = s[keep]
    p = np.column_stack([np.interp(samples, knots, axis) for axis in position[keep].T])
    return p, Slerp(knots, rotation[keep])(samples)


def evaluate(clip_id):
    file = SHOTS / clip_id / "poses.json"
    frames = json.loads(file.read_bytes())["frames"]
    matrices = np.asarray([f["transform_matrix"] for f in frames], dtype=float)
    if matrices.shape != (len(frames), 4, 4) or len(frames) < 30 or not np.isfinite(matrices).all():
        raise ValueError("invalid_pose_array")
    if not np.allclose(matrices[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("invalid_homogeneous_row")
    basis = matrices[:, :3, :3]
    if (not np.allclose(basis @ basis.transpose(0, 2, 1), np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(basis), 1, atol=1e-3)):
        raise ValueError("invalid_rotation")
    p = matrices[:, :3, 3]
    r = Rotation.from_matrix(basis)
    dpos, dang = traveled(p, r)
    length, angle = dpos.sum(), dang.sum()
    # Focus on translatable shots, so percentage of path length is meaningful.
    if length < 1e-3 or np.linalg.norm(p - p[0], axis=1).max() < 1e-3:
        raise ValueError("near_zero_translation")
    scales = [length, angle if angle >= np.deg2rad(1) else np.inf]
    s = progress(p, r, scales)
    if np.any((np.diff(s) == 0) & (dang > 1e-10)):
        raise ValueError("rotation_only_at_collapsed_knot")
    p_at_knots, r_at_knots = on_path(s, p, r, s)
    ref_p, ref_r = on_path(s, p, r, GEOMETRY_GRID)
    result = {
        "source_frames": len(frames),
        "original_translation_length_dataset_units": float(length),
        "original_total_rotation_deg": float(np.rad2deg(angle)),
        "native_reconstruction_max_position_pct_length": float(
            100 * np.linalg.norm(p_at_knots - p, axis=1).max() / length),
        "native_reconstruction_max_rotation_deg": float(
            np.rad2deg((r_at_knots.inv() * r).magnitude()).max()),
    }
    curves = {
        "uniform": TIME, "accelerate": TIME**2, "decelerate": 1 - (1 - TIME)**2,
        "middle_pause": np.interp(TIME, [0, .4, .6, 1], [0, .5, .5, 1]),
    }
    for name, requested in curves.items():
        out_p, out_r = on_path(s, p, r, requested)
        # The evaluator sees output poses only. It re-estimates progress using
        # lengths and rotation angles, independently of the commanded time map.
        observed = progress(out_p, out_r, scales)
        aligned_p, aligned_r = on_path(observed, out_p, out_r, GEOMETRY_GRID)
        position_error = np.linalg.norm(ref_p - aligned_p, axis=1)
        orientation_error = (ref_r.inv() * aligned_r).magnitude()
        result[name] = {
            "path_position_mae_pct_length": float(100 * position_error.mean() / length),
            "path_orientation_mae_deg": float(np.rad2deg(orientation_error.mean())),
            "tempo_mae_pct_progress": float(100 * np.mean(abs(requested - observed))),
            "midpoint_observed_pct_progress": float(100 * observed[60]),
            "held_interval_observed_pct_progress": float(100 * (observed[72] - observed[48])),
            "endpoint_position_pct_length": float(100 * np.linalg.norm(p[-1] - out_p[-1]) / length),
            "endpoint_rotation_deg": float(np.rad2deg((r[-1].inv() * out_r[-1]).magnitude())),
        }
    return result


def main():
    audit = json.loads(MANIFEST.with_name("split_audit.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == audit["manifest_sha256"]
    rows = [row for row in read_manifest() if row["split"] == "A"]
    random.Random(SEED).shuffle(rows)
    skipped = Counter()
    sources = set()
    clips = {}
    for row in rows:
        if row["source_id"] in sources:
            skipped["repeat_source"] += 1
            continue
        try:
            measured = evaluate(row["clip_id"])
        except ValueError as exc:
            skipped[str(exc)] += 1
            continue
        clips[row["clip_id"]] = {"source": row["source_id"], **measured}
        sources.add(row["source_id"])
        if len(clips) == COUNT:
            break
    if len(clips) != COUNT:
        raise RuntimeError("Insufficient eligible A sources")
    summary = {}
    for name in ("uniform", "accelerate", "decelerate", "middle_pause"):
        metrics = [shot[name] for shot in clips.values()]
        summary[name] = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    recovery = {k: max(s[k] for s in clips.values()) for k in (
        "native_reconstruction_max_position_pct_length", "native_reconstruction_max_rotation_deg")}
    result = {
        "shots": len(clips), "split": "A", "eligible_pool_before_filtering": len(rows),
        "seed": SEED, "different_sources": len(sources), "skipped": dict(skipped),
        "source_frame_range": [min(s["source_frames"] for s in clips.values()),
                               max(s["source_frames"] for s in clips.values())],
        "output_frames": len(TIME), "path_evaluation_points": len(GEOMETRY_GRID),
        "progress_definition": (
            "Normalized cumulative per-step translation/source total translation plus "
            "rotation/source total rotation. Ignore the rotation term below 1 degree "
            "total rotation. The same source scales apply when measuring output."),
        "sampling": (
            "Fixed shuffled A manifest order, retain first shot per source. Finite rigid poses "
            "with at least 30 frames, total translation and max displacement from start both "
            ">=0.001 dataset units. Pure rotation shots are outside this check."),
        "mean_over_shots": summary, "worst_original_reconstruction": recovery,
        "clips": clips,
    }
    (HERE / "geometry_results.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "clips"}, indent=2))


if __name__ == "__main__":
    main()
