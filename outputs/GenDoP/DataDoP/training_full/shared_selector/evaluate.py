"""Evaluate frozen demonstration weights on B against the same 32 uniformly weighted A shots."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "paired_win"))
from pair_data import partition

TIE_ATOL = 1e-7
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 20261127


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def histogram(array):
    h = array.astype(np.float64)
    if h.ndim != 2 or h.shape[1] != 19 or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError("Expected nonnegative finite 19-bin motion histograms")
    totals = h.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(totals, 1, rtol=1e-5, atol=1e-7)
    return h / totals


def tv(a, b):
    return 0.5 * np.abs(a - b).sum(axis=-1)


def paired_summary(uniform, other, sources):
    improvement = uniform - other
    wins = improvement > TIE_ATOL
    losses = improvement < -TIE_ATOL
    ties = ~(wins | losses)
    labels, index = np.unique(sources, return_inverse=True)
    n_per_source = np.bincount(index)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(labels), size=(BOOTSTRAP_REPEATS, len(labels)))
    draw_n = n_per_source[draws].sum(axis=1)

    def bootstrap_means(values):
        by_source = np.bincount(index, weights=values)
        return by_source[draws].sum(axis=1) / draw_n

    def interval(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    uniform_mean = float(uniform.mean())
    draw_uniform = bootstrap_means(uniform)
    draw_gain = bootstrap_means(improvement)
    return dict(shots=len(uniform), sources=len(labels), uniform_mean_tv=uniform_mean,
                weighted_mean_tv=float(other.mean()), mean_gain=float(improvement.mean()),
                relative_reduction=float(improvement.mean() / uniform_mean) if uniform_mean else None,
                wins=int(wins.sum()), ties=int(ties.sum()), losses=int(losses.sum()),
                win_fraction=float(wins.mean()), median_gain=float(np.median(improvement)),
                mean_gain_ci95=interval(draw_gain), win_fraction_ci95=interval(bootstrap_means(wins)),
                relative_reduction_ci95=interval(draw_gain / draw_uniform) if (draw_uniform > 0).all() else None)


def json_output(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def run():
    packed, scores_file = ROOT / "prepared.npz", ROOT / "scores.npz"
    pack_sha = sha256(packed)
    a_rows, b_rows, _ = partition()
    with np.load(packed, allow_pickle=False) as data:
        a_ids, b_ids = data["train_indices"], data["feedback_indices"]
        candidates = data["feedback_candidates"]
        train, truth = histogram(data["train_hist"]), histogram(data["feedback_hist"])
    expected_a = {int(r["global_index"]): r for r in a_rows}
    expected_b = {int(r["global_index"]): r for r in b_rows}
    if (len(a_ids), len(b_ids)) != (19314, 3508) or set(a_ids) != set(expected_a) or set(b_ids) != set(expected_b):
        raise ValueError("Query or library membership differs from the fixed A/B split")
    if len(train) != len(a_ids) or len(truth) != len(b_ids) or candidates.shape != (len(b_ids), 32):
        raise ValueError("Packed array shapes do not match the cohort")
    if candidates.dtype.kind not in "iu" or candidates.min() < 0 or candidates.max() >= len(a_ids):
        raise ValueError("Out-of-library demonstration ID")
    if np.any(np.diff(np.sort(candidates, axis=1), axis=1) == 0):
        raise ValueError("Repeated candidate inside a query")
    sources = np.array([expected_b[i]["source_id"] for i in b_ids])
    if set(sources).intersection(r["source_id"] for r in a_rows):
        raise ValueError("Feedback query source also appears in A")
    with np.load(scores_file, allow_pickle=False) as file:
        if str(file["prepared_sha256"].item()) != pack_sha:
            raise ValueError("Weights belong to another prepared candidate pool")
        np.testing.assert_array_equal(file["feedback_indices"], b_ids)
        np.testing.assert_array_equal(file["feedback_candidates"], candidates)
        weights = file["weights"].astype(np.float64)
        if "selector_sha256" in file and str(file["selector_sha256"].item()) != sha256(ROOT / "selector.pt"):
            raise ValueError("Weights belong to another selector checkpoint")
    if weights.shape != candidates.shape or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid demonstration weights")
    totals = weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(totals, 1, rtol=1e-5, atol=1e-7)
    weights /= totals
    refs = train[candidates]
    mean_pred = refs.mean(axis=1)
    weighted_pred = np.einsum("ij,ijk->ik", weights, refs)
    uniform = tv(mean_pred, truth)
    learned = tv(weighted_pred, truth)
    mixed = tv(0.75 * weighted_pred + 0.25 * mean_pred, truth)
    candidate_error = tv(refs, truth[:, None])
    best = candidate_error.argmin(axis=1)
    selected = weights.argmax(axis=1)
    order = np.arange(len(b_ids))
    static = np.isclose(truth[:, -1], 1)

    per_shot = []
    for j, global_id in enumerate(b_ids):
        row = expected_b[global_id]
        win = uniform[j] - learned[j]
        per_shot.append(dict(global_index=int(global_id), clip_id=row["clip_id"], source_id=row["source_id"],
                             translation_class="static" if static[j] else "moving",
                             uniform_tv=float(uniform[j]), selected_tv=float(learned[j]),
                             uniform_minus_selected=float(win),
                             outcome="win" if win > TIE_ATOL else "loss" if win < -TIE_ATOL else "tie",
                             mixed75_tv=float(mixed[j]), text_top1_tv=float(candidate_error[j, 0]),
                             selected_top1_tv=float(candidate_error[j, selected[j]]),
                             best_single_tv=float(candidate_error[j, best[j]])))
    output = ROOT / "per_shot.csv"
    tmp = output.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_shot[0].keys())
        writer.writeheader()
        writer.writerows(per_shot)
    tmp.replace(output)
    json_output(ROOT / "per_shot.json", per_shot)
    summary = dict(protocol=dict(metric="half L1 of query histogram and weighted candidate histogram",
                                 representation="three time phases, six signed local translation axes, plus static bin",
                                 tie_atol=TIE_ATOL, bootstrap_unit="source_id",
                                 bootstrap_repeats=BOOTSTRAP_REPEATS, bootstrap_seed=BOOTSTRAP_SEED),
                   prepared_sha256=pack_sha, weight_archive_sha256=sha256(scores_file),
                   selector_sha256=sha256(ROOT / "selector.pt"),
                   primary=paired_summary(uniform, learned, sources),
                   mixed75=paired_summary(uniform, mixed, sources),
                   single_candidate_mean_tv=dict(text_top1=float(candidate_error[:, 0].mean()),
                                                 selected_top1=float(candidate_error[order, selected].mean()),
                                                 best_with_true_query=float(candidate_error[order, best].mean())),
                   by_translation_class={})
    for name, keep in (("static", static), ("moving", ~static)):
        summary["by_translation_class"][name] = paired_summary(uniform[keep], learned[keep], sources[keep]) if keep.any() else {"shots": 0}
    json_output(ROOT / "summary.json", summary)
    print(json.dumps(summary["primary"]), flush=True)


if __name__ == "__main__":
    run()
