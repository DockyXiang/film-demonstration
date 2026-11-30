"""Paired prompt probe, frozen GenDoP text-only baseline. Run with its existing venv."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
DECODER = HERE.parent / "GenDoP/inference/infer_mix.py"
SEEDS = (173, 421, 927)
GEOMETRY = {
    "right": "The camera moves in a straight line to the right, facing forward.",
    "curve": "The camera moves forward along a path curving to the right, turning to follow the path.",
}
TEMPO = {
    "uniform": "Its movement speed is the same in the first and second halves.",
    "front_fast": "Its movement speed is fast in the first half and slow in the second half.",
    "front_slow": "Its movement speed is slow in the first half and fast in the second half.",
}


def load_decoder():
    spec = importlib.util.spec_from_file_location("july_decoder", DECODER)
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    return decoder


def path_features(poses):
    position = poses[:, :3, 3]
    steps = np.linalg.norm(np.diff(position, axis=0), axis=1)
    length = np.r_[0.0, steps.cumsum()]
    total = float(length[-1])
    result = {"total_length": total, "half_fraction": None, "uniform_progress_mae": None}
    if total < 1e-8:
        return result, None
    progress = length / total
    time = np.linspace(0, 1, len(poses))
    result["half_fraction"] = float(np.interp(0.5, time, progress))
    result["uniform_progress_mae"] = float(np.abs(progress - time).mean())
    keep = np.r_[True, np.diff(length) > 0]
    equally_spaced = np.linspace(0, 1, 101)
    samples = np.column_stack([
        np.interp(equally_spaced, progress[keep], dim[keep]) for dim in position.T
    ])
    return result, samples


def aggregate(values):
    return float(np.mean(values)) if values else None


def main():
    decoder = load_decoder()
    model = decoder.build_model()
    rows = []
    comparisons = []
    for geometry, instruction in GEOMETRY.items():
        batch = [(tempo, seed, instruction + " " + suffix)
                 for tempo, suffix in TEMPO.items() for seed in SEEDS]
        outputs = decoder.rollout(model, [r[2] for r in batch], [r[1] for r in batch],
                                  "july", adapter=None)
        samples = {}
        for (tempo, seed, prompt), native in zip(batch, outputs):
            poses, status = decoder.decode(native, "july")
            row = {"geometry": geometry, "tempo": tempo, "seed": seed, "prompt": prompt,
                   "decode": status, "tokens": native.tolist()}
            if poses is not None:
                poses = decoder.canonical(poses, False)
                row["xyz"] = poses[:, :3, 3].tolist()
                info, spatial = path_features(poses)
                row.update(info)
                if spatial is not None:
                    samples[(tempo, seed)] = info, spatial, poses[-1, :3, :3]
            rows.append(row)
        for seed in SEEDS:
            for ta, tb in (("front_fast", "front_slow"), ("front_fast", "uniform"),
                           ("uniform", "front_slow")):
                if (ta, seed) not in samples or (tb, seed) not in samples:
                    continue
                a, path_a, rot_a = samples[(ta, seed)]
                b, path_b, rot_b = samples[(tb, seed)]
                normalizer = (a["total_length"] + b["total_length"]) / 2
                distances = np.linalg.norm(path_a - path_b, axis=1)
                comparisons.append({
                    "geometry": geometry, "seed": seed, "a": ta, "b": tb,
                    "half_fraction_difference": a["half_fraction"] - b["half_fraction"],
                    "arclength_matched_mean_position_gap_over_length": float(distances.mean() / normalizer),
                    "endpoint_gap_over_length": float(distances[-1] / normalizer),
                    "absolute_length_gap_over_mean_length": abs(a["total_length"] - b["total_length"]) / normalizer,
                    "end_rotation_gap_deg": float(np.rad2deg(Rotation.from_matrix(rot_a.T @ rot_b).magnitude())),
                })
    valid = [r for r in rows if r["decode"] == "valid"]
    moving = [r for r in valid if r["half_fraction"] is not None]
    extremes = [c for c in comparisons if c["a"] == "front_fast" and c["b"] == "front_slow"]
    summary = {
        "requested": len(rows), "valid": len(valid), "moving": len(moving),
        "paired_extremes": len(extremes),
        "fast_before_slow_gt": sum(c["half_fraction_difference"] > 0 for c in extremes),
        "expected_opposite_sides_of_half": sum(
            all(any(r["geometry"] == c["geometry"] and r["seed"] == c["seed"] and r["tempo"] == tempo
                    and sign * (r["half_fraction"] - 0.5) > 0 for r in moving)
                for tempo, sign in (("front_fast", 1), ("front_slow", -1))) for c in extremes),
        "mean_half_fraction_by_prompt": {
            t: aggregate([r["half_fraction"] for r in moving if r["tempo"] == t]) for t in TEMPO
        },
        "extremes_mean": {
            k: aggregate([c[k] for c in extremes]) for k in
            ["half_fraction_difference", "arclength_matched_mean_position_gap_over_length",
             "endpoint_gap_over_length", "absolute_length_gap_over_mean_length", "end_rotation_gap_deg"]
        },
    }
    result = {
        "protocol": {
            "checkpoint": "weights/GenDoP/text_motion.safetensors", "adapter": None,
            "conditioning": "text only", "sampling": "july, top-k 10, paired per-row CUDA RNG, batch 9 per geometry",
            "series": "30 poses per valid rollout. No physical duration is specified; compare equal normalized times.",
            "half_fraction": "Cumulative 3D translation distance at normalized time 0.5 (linear interp.) / total distance.",
            "position_gaps": "First pose canonicalized, positions in native decoded units. Mean pointwise Euclidean distance at 101 common normalized translation arc-length levels, divided by pair mean total length. Endpoint uses the final sample. No per-path rescaling.",
            "seeds": SEEDS, "geometry": GEOMETRY, "tempo": TEMPO,
        }, "summary": summary, "pairs": comparisons, "rollouts": rows,
    }
    (HERE / "prompt_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
