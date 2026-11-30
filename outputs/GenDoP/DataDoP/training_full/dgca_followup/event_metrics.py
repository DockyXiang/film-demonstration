"""Post-generation checks on start/stop and changes of travel direction."""
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation


def increments(poses):
    translations = np.diff(poses[:, :3, 3], axis=0)
    rotations = poses[:-1, :3, :3].transpose(0, 2, 1) @ poses[1:, :3, :3]
    degrees = np.rad2deg(Rotation.from_matrix(rotations).magnitude())
    return translations, degrees


def thresholds(continuous):
    movement, degrees = continuous
    return (max(.01, np.quantile(np.linalg.norm(movement, axis=1), .8) / 4),
            max(.5, np.quantile(degrees, .8) / 4))


def events(continuous, limits):
    movement, degrees = continuous
    speed = np.linalg.norm(movement, axis=1)
    active = median_filter(((speed > limits[0]) | (degrees > limits[1])).astype(np.uint8),
                           size=3, mode="nearest")
    result = dict(start=[], stop=[], turn=[])
    for i in range(2, len(active) - 1):
        if active[i-2] == active[i-1] and active[i] == active[i+1] and active[i-1] != active[i]:
            result["start" if active[i] else "stop"].append(i)
    # Only changes in direction of translational travel are counted as turns.
    candidates = []
    for i in range(3, len(speed) - 2):
        left = movement[i-3:i].mean(0)
        right = movement[i:i+3].mean(0)
        l, r = np.linalg.norm(left), np.linalg.norm(right)
        if min(l, r) <= limits[0] or not np.all(speed[i-1:i+1] > limits[0]):
            continue
        angle = np.rad2deg(np.arccos(np.clip(np.dot(left, right) / (l * r), -1, 1)))
        if angle >= 60:
            candidates.append((angle, i))
    for _, i in sorted(candidates, key=lambda v: (-v[0], v[1])):
        if all(abs(i - j) > 3 for j in result["turn"]):
            result["turn"].append(i)
    result["turn"].sort()
    return result


def match(expected, actual):
    # In chronological order, maximize matches within three pose steps, then minimize timing error.
    best = [[(0, 0)] * (len(actual) + 1) for _ in range(len(expected) + 1)]
    for i, left in enumerate(expected, 1):
        for j, right in enumerate(actual, 1):
            score = max(best[i - 1][j], best[i][j - 1])
            distance = abs(left - right)
            if distance <= 3:
                count, neg_error = best[i - 1][j - 1]
                score = max(score, (count + 1, neg_error - distance))
            best[i][j] = score
    count, neg_error = best[-1][-1]
    return count, len(expected) - count, len(actual) - count, -neg_error


def evaluate_sequences(ids, bundles, feature_dir, decode):
    kinds = ("start", "stop", "turn")
    totals = {name: {kind: np.zeros(4, dtype=np.int64) for kind in kinds} for name in bundles}
    empty = {kind: [] for kind in kinds}
    for i, key in enumerate(ids):
        with np.load(Path(feature_dir) / (str(key) + ".npz"), allow_pickle=False) as shot:
            reference = increments(shot["c2w"].astype(np.float64))
        limits = thresholds(reference)
        expected = events(reference, limits)
        for name, (tokens, lengths) in bundles.items():
            for k, length in enumerate(lengths[i]):
                predicted_poses, _ = decode(tokens[i, k, :int(length)], "july")
                actual = empty if predicted_poses is None else events(increments(predicted_poses), limits)
                for kind in kinds:
                    totals[name][kind] += match(expected[kind], actual[kind])
    result = {}
    for name, by_kind in totals.items():
        result[name] = {}
        for kind, counts in by_kind.items():
            tp, fn, fp, error = map(int, counts)
            result[name][kind] = dict(matches=tp, missed=fn, extra=fp,
                                      f1=2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else None,
                                      matched_mean_step_error=error/tp if tp else None)
    return result
