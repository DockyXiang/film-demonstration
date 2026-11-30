"""Score the final constant-strength checkpoint on the original held B sources."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FOLLOW = HERE.parent
sys.path.insert(0, str(FOLLOW / "paired3_pilot"))
import eval_pilot as previous

cal, ev, val, old = previous.cal, previous.ev, previous.val, previous.old
ARMS = ("baseline", "event", "consistent")
METRICS = ("f1", "coverage", "clatr_clip", "clatr_fid")


def training_checkpoint():
    out = HERE / "training"
    complete = cal.read(out / "complete.json")
    protocol = cal.read(HERE / "protocol.json")
    source = FOLLOW / "event/training/protocol.json"
    assert complete["state"] == "complete" and complete["smoke"] is False and protocol["smoke"] is False
    assert complete["protocol_sha256"] == ev.digest(HERE / "protocol.json")
    assert protocol["original_protocol_sha256"] == ev.digest(source)
    assert protocol["runner_sha256"] == ev.digest(HERE / "train.py")
    assert all(protocol[k] == .5 for k in ("training_residual_strength", "sampling_residual_strength", "inference_residual_strength"))
    assert complete["residual_strength"] == .5 and complete["reloaded_logit_max_abs_diff"] <= 1e-6
    assert protocol["closed_loop_counts"] == {"A": 19314, "B": 3508}
    for i in (1, 2):
        r = cal.read(out / f"round{i}/training.json")
        assert r["protocol_sha256"] == complete["protocol_sha256"]
        assert r["adapter_updates"] == 4829 and r["selector_updates"] == 1207
    raw = out / "round2/models/adapter.pt"
    assert ev.digest(raw) == r["outputs"]["adapter.pt"] == complete["raw_sha256"]
    assert ev.digest(out / "models/half.pt") == complete["deployment_sha256"]
    return raw


def references(ids, sources, seeds, baseline, check_native):
    paper = cal.read(old.PAPER / "scores.json")
    historical = cal.read(FOLLOW / "comparison.json")["arms"]
    event_protocol = cal.read(FOLLOW / "validation/event/protocol.json")
    assert len(ids) == len(set(ids)) == 1321 and len(set(sources)) == 103
    assert seeds.shape == (1321, 3) and event_protocol["seeds_sha256"] == val.hash_json(seeds.tolist())
    assert event_protocol["id_sha256"] == val.hash_json(ids) and event_protocol["batch"] == cal.BATCH
    assert event_protocol["baseline_sha256"] == val.hash_json(baseline.tolist())
    assert paper["seeds_sha256"] == val.hash_json(seeds[:, 0].tolist()) and paper["sample_root"] == val.ROOTS[0]
    assert paper["model_sha256"] == old.enc.HASH and paper["evaluator_seed"] == old.enc.RNG_SEED
    assert paper["raw_checkpoints"]["baseline"] == ev.weights("baseline")[1] == ev.BACKBONE
    assert paper["raw_checkpoints"]["event"] == event_protocol["raw_checkpoint_sha256"] == ev.digest(
        FOLLOW / "event/training/round2/models/adapter.pt")
    files = {"baseline": old.PAPER / "baseline_native.npz", "event": FOLLOW / "validation/event/results.npz"}
    arms = {}
    for name, path in files.items():
        assert ev.digest(path) == paper["generation_file_sha256"][name]
        arms[name] = old.read_rollouts(name, path, ids, seeds, sources, baseline)
        costs = arms[name][0]
        np.testing.assert_allclose(costs.mean(), historical[name]["mean_cost"], rtol=0, atol=1e-10)
        assert int((costs.mean(1) < baseline.mean(1)).sum()) == historical[name]["shot_wins"]
        if check_native:
            # The archived unadapted native sequences cover draw zero; its other
            # two costs are independently validated against the per-seed batch cache.
            with np.load(path, allow_pickle=False) as pack:
                native, lengths = pack["native"], pack["lengths"]
                if name == "baseline":
                    native, lengths = native[:, None, :], lengths[:, None]
                for i, key in enumerate(ids):
                    truth = ev.reference(key)[::4]
                    for j, (seq, length) in enumerate(zip(native[i], lengths[i], strict=True)):
                        value = cal.metric(seq[:length], truth, False)
                        np.testing.assert_allclose(value, costs[i, j], rtol=0, atol=1e-10)
    assert historical["event"]["shot_wins"] == 733
    return arms, paper


def write_shots(ids, sources, seeds, costs):
    means = {a: costs[a].mean(1) for a in ARMS}
    file = HERE / "per_shot.csv"
    tmp = file.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clip_id", "source_id", *[f"seed_{j}" for j in range(3)],
                         *[f"{a}_cost_{j}" for a in ARMS for j in range(3)], *[f"{a}_mean" for a in ARMS],
                         "event_wins", "consistent_wins"])
        for i, key in enumerate(ids):
            writer.writerow([key, sources[i], *seeds[i], *[c for a in ARMS for c in costs[a][i]],
                             *[means[a][i] for a in ARMS],
                             *[int(means[a][i] < means["baseline"][i]) for a in ARMS[1:]]])
    tmp.replace(file)
    return ev.digest(file)


@torch.inference_mode()
def evaluate(check_reference=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    rows, seeds, baseline, padding = cal.data(False)
    assert padding == 0
    ids = [r["clip_id"] for r in rows]
    sources = [r["source_id"] for r in rows]
    arms, archive = references(ids, sources, seeds, baseline, check_reference)
    if check_reference:
        print("Verified 1321 shots, 103 sources, three seed roots, previous 733 wins, and archived native sequences.")
        return
    raw = training_checkpoint()
    folder = HERE / "validation"
    folder.mkdir(exist_ok=True)
    cal.run(argparse.Namespace(stage="validation", checkpoint=raw, alpha=.5), folder, False)
    archive_file = folder / "results.npz"
    assert ev.digest(archive_file) == cal.read(folder / "summary.json")["results_sha256"]
    assert cal.read(folder / "protocol.json")["raw_checkpoint_sha256"] == ev.digest(raw)
    arms["consistent"] = old.read_rollouts("consistent", archive_file, ids, seeds, sources, baseline)
    hashes = {a: archive["raw_checkpoints"][a] for a in ARMS[:2]}
    hashes["consistent"] = ev.digest(raw)
    paper = previous.paper_scores(rows, arms, hashes, folder, archive)
    methods = previous.summarize(arms, paper["methods"])
    costs = {a: arms[a][0] for a in ARMS}
    stats = val.statistics(np.stack([costs[a] for a in ARMS]), sources, val.ROOTS)
    candidate = methods["consistent"]
    wins = candidate["strict_shot_wins"]
    delta = {a: {m: candidate[m] - methods[a][m] for m in (*METRICS, "mean_cost", "shot_win_fraction")}
             for a in ARMS[:2]}
    summary = dict(state="complete", split="B_validation", shots=len(ids), sources=len(set(sources)),
                   historical_strict_shot_wins=733, beats_historical_win_rate=wins > 733,
                   delta_wins_vs_event=wins-733, min_wins_to_exceed_55_49pct=734, four_metrics_draw_index=0,
                   seed_roots=list(val.ROOTS), id_sha256=val.hash_json(ids), seeds_sha256=val.hash_json(seeds.tolist()),
                   alpha=.5, metric_tolerances_vs_baseline=previous.LIMITS, methods=methods,
                   candidate_minus_reference=delta, paper=paper, model_sha256=hashes,
                   generation_sha256={a: archive["generation_file_sha256"][a] for a in ARMS[:2]} | {"consistent": ev.digest(archive_file)},
                   training_sha256=ev.digest(HERE / "training/complete.json"), archived_paper_sha256=ev.digest(old.PAPER / "scores.json"),
                   evaluator_sha256=old.enc.HASH, evaluator_seed=old.enc.RNG_SEED, evaluation_code_sha256=ev.digest(Path(__file__)),
                   consistent_vs_baseline=stats["pairs"]["paired_baseline"], consistent_vs_event=stats["pairs"]["paired_previous"],
                   per_shot_sha256=write_shots(ids, sources, seeds, costs))
    ev.save(HERE / "summary.json", summary)
    print(methods, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-reference", action="store_true")
    evaluate(parser.parse_args().check_reference)
