"""Compare the paired-draw feedback policy to its archived shot-feedback control."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
TIMING = OUT.parent / "update_timing"
sys.path.insert(0, str(TIMING))
import eval_timing as timing

prior, ev, cal, val = timing.prior, timing.ev, timing.cal, timing.val
ARM = "per_draw"
ARMS = ("baseline", "tail", ARM)


def controls(rows, ids, seeds, truths):
    previous = cal.read(TIMING / "summary.json")
    p = previous["protocol"]
    assert previous["state"] == "complete" and previous["report_tag"] == val.hash_json(p)
    assert p["backbone"] == ev.weights("baseline")[1] == ev.BACKBONE
    assert p["id_sha256"] == val.hash_json(ids) and p["seed_sha256"] == val.hash_json(seeds.tolist())
    assert p["evaluator_sha256"] == prior.old.enc.HASH and p["evaluator_seed"] == prior.old.enc.RNG_SEED
    assert p["eval_code_sha256"] == ev.digest(TIMING / "eval_timing.py")
    assert p["model_sha256"]["tail"] == ev.digest(TIMING / "tail/adapter.pt")
    assert p["train_records"]["tail"] == ev.digest(TIMING / "tail/training.json")
    assert previous["per_shot_sha256"] == ev.digest(TIMING / "per_shot.csv")
    with (TIMING / "per_shot.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert [r["clip_id"] for r in saved] == ids
    assert [r["source_id"] for r in saved] == [r["source_id"] for r in rows]
    np.testing.assert_array_equal(seeds, [[int(r[f"seed_{j}"]) for j in range(3)] for r in saved])
    arms = {}
    for arm, folder, tag in (("baseline", prior.OUT / "feedback/baseline", p["baseline_archive_tag"]),
                             ("tail", TIMING / "rollouts/tail", previous["report_tag"])):
        costs = np.empty_like(seeds, dtype=float)
        poses = {}
        for i in range(0, len(ids), cal.BATCH):
            batch = slice(i, i + cal.BATCH)
            for j in range(3):
                with np.load(folder / f"draw{j}/{i:06}.npz", allow_pickle=False) as f:
                    assert str(f["tag"]) == tag and str(f["checkpoint"]) == p["model_sha256"][arm]
                    np.testing.assert_array_equal(f["ids"], ids[batch])
                    np.testing.assert_array_equal(f["seeds"], seeds[batch, j])
                    for k, native, n in zip(ids[batch], f["native"], f["lengths"], strict=True):
                        assert 0 < n <= 301 and np.all(native[n:] == -1)
                        assert np.all((native[:n] >= 0) & (native[:n] < 260))
                        if j == 0:
                            poses[k] = ev.july.decode(native[:n], "july")
                    costs[batch, j] = [cal.metric(native[:n], t, True) for native, n, t
                                       in zip(f["native"], f["lengths"], truths[batch], strict=True)]
                    np.testing.assert_allclose(costs[batch, j], f["costs"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(costs, [[float(r[f"{arm}_cost_{j}"]) for j in range(3)] for r in saved],
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(costs.mean(), previous["methods"][arm]["mean_cost"], rtol=0, atol=1e-10)
        arms[arm] = costs, poses
    wins = int((arms["tail"][0].mean(1) < arms["baseline"][0].mean(1)).sum())
    assert wins == previous["methods"]["tail"]["strict_shot_wins"] == 75 and len(ids) == 256
    return previous, arms


def verify_training():
    new = cal.read(OUT / "model/training.json")
    old = cal.read(TIMING / "tail/training.json")
    current = cal.read(OUT / "model/protocol.json")
    historical = cal.read(TIMING / "tail/protocol.json")
    canonical = json.dumps(current, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert new["protocol_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert new["matched_control_protocol_sha256"] == old["protocol_sha256"]
    assert current["experiment_code_sha256"] == ev.digest(OUT / "train_feedback.py")
    for key in ("initial_adapter_sha256", "initial_selector_sha256", "alpha", "order", "source",
                "teacher_updates", "generated_updates", "teacher_selector_updates", "generated_selector_updates"):
        assert new[key] == old[key], key
    for key in historical.keys() - {"feedback"}:
        assert current[key] == historical[key], key
    assert current["per_draw"]["coefficient"] == 1 and set(current["per_draw"]["scope"]) == {"A", "B_meta"}
    assert current["per_draw"]["definition"] == "candidate_cost - same_seed_baseline_cost"
    assert new["arm"] == "per_draw_tail" and new["selector_sha256"] == ev.digest(OUT / "model/selector.pt")
    assert new["alpha"] == .5 and historical["schedule"]["tail"] == [[r["mode"], r["block"]] for r in new["history"]]
    for lhs, rhs in zip(new["history"], old["history"], strict=True):
        assert all(lhs[k] == rhs[k] for k in ("mode", "block", "a_updates", "b_updates"))
    assert new["adapter_sha256"] == ev.digest(OUT / "model/adapter.pt")
    metadata = torch.load(OUT / "model/adapter.pt", map_location="cpu", weights_only=True)
    assert metadata["raw_weights"] and metadata["deployment_alpha"] == .5
    return new


def comparison(arms, sources):
    base, control, candidate = [arms[a][0].mean(1) for a in ARMS]
    old, new = control < base, candidate < base
    change = new.astype(float) - old
    labels, groups = np.unique(sources, return_inverse=True)
    counts = np.bincount(groups)
    summed = np.bincount(groups, weights=change)
    draw = np.random.default_rng(val.BOOT_SEED).integers(len(labels), size=(20000, len(labels)))
    boot = summed[draw].sum(1) / counts[draw].sum(1)
    return dict(tail_wins_vs_gendop=int(old.sum()), per_draw_wins_vs_gendop=int(new.sum()),
                per_draw_win_fraction_vs_gendop=float(new.mean()),
                per_draw_wins_directly_vs_tail=int((candidate < control).sum()),
                direct_win_fraction_vs_tail=float((candidate < control).mean()),
                win_delta_count=int(new.sum() - old.sum()), win_delta_fraction=float(change.mean()),
                win_delta_source_cluster_95ci=np.quantile(boot, [.025, .975]).tolist(),
                bootstrap_draws=len(draw), bootstrap_seed=val.BOOT_SEED,
                both_win=int((new & old).sum()), gained=int((new & ~old).sum()),
                lost=int((~new & old).sum()), neither_win=int((~new & ~old).sum()),
                geometry_delta=float((candidate - control).mean()))


def write_shots(rows, seeds, arms):
    file = OUT / "per_shot.csv"
    temp = file.with_suffix(".csv.part")
    means = {arm: arms[arm][0].mean(1) for arm in ARMS}
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clip_id", "source_id", *[f"seed_{j}" for j in range(3)],
                         *[f"{arm}_cost_{j}" for arm in ARMS for j in range(3)],
                         *[f"{arm}_mean" for arm in ARMS], "tail_wins", "per_draw_wins"])
        for i, r in enumerate(rows):
            writer.writerow([r["clip_id"], r["source_id"], *seeds[i], *[v for a in ARMS for v in arms[a][0][i]],
                             *[means[a][i] for a in ARMS], *[int(means[a][i] < means["baseline"][i]) for a in ARMS[1:]]])
    temp.replace(file)
    return ev.digest(file)


@torch.inference_mode()
def run(check_reference):
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    rows, ids, seeds = prior.feedback()
    pixels, truths = [], []
    for key in ids:
        with np.load(ev.DATA / "features" / (key + ".npz"), allow_pickle=False) as feature:
            pixels.append(feature["visual"])
            truths.append(feature["c2w"])
    previous, arms = controls(rows, ids, seeds, truths)
    if check_reference:
        print("Original and control trajectories, costs and seeds verified for all 256 shots; control 75 wins.")
        return
    training = verify_training()
    hashes = {**{a: previous["protocol"]["model_sha256"][a] for a in ("baseline", "tail")},
              ARM: training["adapter_sha256"]}
    protocol = dict(split="B_select", shots=len(rows), sources=len({r["source_id"] for r in rows}), alpha=.5,
                    id_sha256=val.hash_json(ids), seed_sha256=val.hash_json(seeds.tolist()), geometry_draws=3,
                    paper_draw=0, archived_control=ev.digest(TIMING / "summary.json"),
                    model_sha256=hashes, training_sha256=ev.digest(OUT / "model/training.json"),
                    eval_code_sha256=ev.digest(Path(__file__)), margins=prior.LIMITS,
                    evaluator_sha256=prior.old.enc.HASH, evaluator_seed=prior.old.enc.RNG_SEED)
    tag = val.hash_json(protocol)
    model = ev.july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    raw = ev.july.load_adapter(OUT / "model/adapter.pt").eval()
    scaled = cal.cl.scaled_adapter(raw, .5).eval()
    cal.cl.check_scaling(raw, scaled, .5)
    # Use the timing experiment's identical sampler with this run's own output directory.
    timing.OUT = OUT
    arms[ARM] = timing.sample_arm(ARM, tag, hashes[ARM], rows, ids, seeds, model, scaled.cuda(),
                                 torch.from_numpy(np.stack(pixels)).cuda(), truths)
    del model, scaled
    torch.cuda.empty_cache()
    ev.save(OUT / "evaluation_progress.json", dict(stage="paper_metrics", shots=len(ids)))
    paper = prior.paper_scores(rows, arms, hashes, OUT)
    methods = prior.summarize(arms, paper["methods"])
    if paper["included_sha256"] == previous["paper"]["included_sha256"]:
        for arm in ("baseline", "tail"):
            for metric in ("f1", "coverage", "clatr_clip", "clatr_fid"):
                np.testing.assert_allclose(methods[arm][metric], previous["methods"][arm][metric], rtol=2e-6, atol=1e-6)
    sources = [r["source_id"] for r in rows]
    stats = val.statistics(np.stack([arms[a][0] for a in ARMS]), sources, (0, 1, 2))
    summary = dict(state="complete", protocol=protocol, tag=tag, methods=methods, paper=paper,
                   feedback_change=comparison(arms, sources), per_draw_vs_tail=stats["pairs"]["paired_previous"],
                   per_draw_vs_original=stats["pairs"]["paired_baseline"], per_shot_sha256=write_shots(rows, seeds, arms))
    ev.save(OUT / "summary.json", summary)
    ev.save(OUT / "evaluation_progress.json", dict(stage="complete", summary_sha256=ev.digest(OUT / "summary.json")))
    print(methods, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-reference", action="store_true")
    run(parser.parse_args().check_reference)
