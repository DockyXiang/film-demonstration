"""Score the two completed timing schedules on the same paired B_select clips."""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "paired3_pilot"))
import eval_pilot as prior

ev, cal, val = prior.ev, prior.cal, prior.val
ARMS = ("baseline", "tail", "interleaved")


def sample_arm(arm, tag, checkpoint, rows, ids, seeds, model=None, adapter=None, pixels=None, truths=None):
    folder = prior.OUT / "feedback" if arm == "baseline" else OUT / "rollouts"
    costs = np.empty((len(ids), 3))
    poses = {}
    for start in range(0, len(ids), cal.BATCH):
        sl = slice(start, start + cal.BATCH)
        for repeat in range(3):
            file = folder / arm / f"draw{repeat}" / f"{start:06}.npz"
            if not file.exists():
                if arm == "baseline":
                    raise FileNotFoundError(file)
                seqs = ev.july.rollout(model, [r["movement"] for r in rows[sl]],
                                       seeds[sl, repeat].tolist(), "july", adapter, pixels[sl])
                native = np.full((len(seqs), 301), -1, dtype=np.int16)
                lengths = np.asarray([len(s) for s in seqs], dtype=np.int16)
                for padded, seq in zip(native, seqs, strict=True):
                    padded[:len(seq)] = seq
                values = [cal.metric(s, t, True) for s, t in zip(seqs, truths[sl], strict=True)]
                cal.cl.atomic_npz(file, tag=tag, checkpoint=checkpoint, ids=ids[sl], seeds=seeds[sl, repeat],
                                  native=native, lengths=lengths, costs=values)
            with np.load(file, allow_pickle=False) as archive:
                assert str(archive["tag"]) == tag and str(archive["checkpoint"]) == checkpoint
                np.testing.assert_array_equal(archive["ids"], ids[sl])
                np.testing.assert_array_equal(archive["seeds"], seeds[sl, repeat])
                costs[sl, repeat] = archive["costs"]
                if repeat == 0:
                    for key, seq, n in zip(ids[sl], archive["native"], archive["lengths"], strict=True):
                        assert 0 < n <= 301 and np.all(seq[n:] == -1) and np.all((seq[:n] >= 0) & (seq[:n] < 260))
                        poses[key] = ev.july.decode(seq[:n], "july")
        if arm != "baseline":
            ev.save(OUT / "evaluation_progress.json", dict(arm=arm, completed=start + len(rows[sl]), total=len(rows)))
    assert np.isfinite(costs).all() and len(poses) == len(rows)
    return costs, poses


def write_shots(rows, seeds, arms):
    path = OUT / "per_shot.csv"
    stage = path.with_suffix(".csv.part")
    means = {arm: arms[arm][0].mean(axis=1) for arm in ARMS}
    with stage.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clip_id", "source_id", *[f"seed_{i}" for i in range(3)],
                         *[f"{arm}_cost_{i}" for arm in ARMS for i in range(3)],
                         *[f"{arm}_mean" for arm in ARMS], "tail_wins", "interleaved_wins"])
        for n, row in enumerate(rows):
            writer.writerow([row["clip_id"], row["source_id"], *seeds[n],
                             *[c for arm in ARMS for c in arms[arm][0][n]],
                             *[means[arm][n] for arm in ARMS],
                             *[int(means[arm][n] < means["baseline"][n]) for arm in ARMS[1:]]])
    stage.replace(path)
    return ev.digest(path)


@torch.inference_mode()
def run(baseline_only=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    rows, ids, seeds = prior.feedback()
    archived = cal.read(prior.OUT / "feedback/scores.json")
    assert ev.weights("baseline")[1] == ev.BACKBONE
    arms = {"baseline": sample_arm("baseline", archived["tag"], ev.BACKBONE, rows, ids, seeds)}
    np.testing.assert_allclose(arms["baseline"][0].mean(), archived["methods"]["baseline"]["mean_cost"],
                               atol=1e-10, rtol=0)
    if baseline_only:
        print(f"Verified {len(ids)} x 3 paired baseline costs; mean={arms['baseline'][0].mean():.8f}", flush=True)
        return

    hashes = {"baseline": ev.BACKBONE}
    histories = {arm: cal.read(OUT / arm / "training.json") for arm in ARMS[1:]}
    for key in ("initial_adapter_sha256", "initial_selector_sha256", "protocol_sha256", "order"):
        assert histories["tail"][key] == histories["interleaved"][key]
    order = histories["tail"]["order"]
    assert set(order) == {"teacher_A", "teacher_B_meta", "generated_A", "generated_B_meta"}
    for key, batches in (("teacher_A", 2560), ("teacher_B_meta", 512), ("generated_A", 512),
                         ("generated_B_meta", 102)):
        assert order[key]["batches"] == batches and order[key]["shots"] == 4 * batches
        assert len(order[key]["shot_order_sha256"]) == 64
        if key.startswith("generated"):
            assert len(order[key]["seed_triples_sha256"]) == 64
    for arm, record in histories.items():
        train_protocol = cal.read(OUT / arm / "protocol.json")
        assert record["arm"] == arm and train_protocol["alpha"] == record["alpha"] == .5
        assert [[h["mode"], h["block"]] for h in record["history"]] == train_protocol["schedule"][arm]
        hashes[arm] = ev.digest(OUT / arm / "adapter.pt")
        assert record["adapter_sha256"] == hashes[arm]
        for mode in ("teacher", "generated"):
            history = [h for h in record["history"] if h["mode"] == mode]
            assert sum(h["a_updates"] for h in history) == record[f"{mode}_updates"] == order[f"{mode}_A"]["batches"]
            assert sum(h["b_updates"] for h in history) == record[f"{mode}_selector_updates"] == order[f"{mode}_B_meta"]["batches"]
    protocol = dict(split="B_select", shots=len(ids), sources=len({r["source_id"] for r in rows}),
                    id_sha256=val.hash_json(ids), seed_sha256=val.hash_json(seeds.tolist()), alpha=.5,
                    checkpoint_selection="final scheduled update for each arm", backbone=ev.BACKBONE,
                    model_sha256=hashes, train_records={a: ev.digest(OUT/a/"training.json") for a in histories},
                    compare="strictly lower mean cost over the three paired seeds per shot",
                    paper_draw=0, geometry_draws=3, margins=prior.LIMITS, target_win_fraction=.7,
                    eval_code_sha256=ev.digest(Path(__file__)), evaluator_sha256=prior.old.enc.HASH,
                    evaluator_seed=prior.old.enc.RNG_SEED, baseline_archive_tag=archived["tag"])
    tag = val.hash_json(protocol)
    model = ev.july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    pixels, truths = [], []
    for key in ids:
        with np.load(ev.DATA / "features" / (key + ".npz"), allow_pickle=False) as features:
            pixels.append(features["visual"])
            truths.append(features["c2w"])
    pixels = torch.from_numpy(np.stack(pixels)).cuda()
    for arm in ARMS[1:]:
        path = OUT / arm / "adapter.pt"
        metadata = torch.load(path, map_location="cpu", weights_only=True)
        assert metadata["raw_weights"] and metadata["deployment_alpha"] == .5
        raw = ev.july.load_adapter(path).eval()
        scaled = cal.cl.scaled_adapter(raw, .5).eval()
        cal.cl.check_scaling(raw, scaled, .5)
        arms[arm] = sample_arm(arm, tag, hashes[arm], rows, ids, seeds, model, scaled.cuda(), pixels, truths)
    del model, scaled, pixels
    torch.cuda.empty_cache()

    ev.save(OUT / "evaluation_progress.json", dict(stage="paper_metrics", shots=len(ids)))
    paper = prior.paper_scores(rows, arms, hashes, OUT)
    methods = prior.summarize(arms, paper["methods"])
    if archived["paper"]["included_sha256"] == paper["included_sha256"]:
        for key in prior.LIMITS:
            metric = "clatr_fid" if key == "clatr_fid_relative" else key
            np.testing.assert_allclose(methods["baseline"][metric], archived["methods"]["baseline"][metric],
                                       rtol=2e-6, atol=1e-6)
    for arm in ARMS[1:]:
        methods[arm]["target_wins_reached"] = methods[arm]["strict_shot_wins"] >= math.ceil(.70 * len(ids))
    stats = val.statistics(np.stack([arms[a][0] for a in ARMS]), [r["source_id"] for r in rows], (0, 1, 2))
    report = dict(state="complete", protocol=protocol, methods=methods, paper=paper, report_tag=tag,
                  interleaved_vs_tail=stats["pairs"]["paired_previous"],
                  interleaved_vs_original=stats["pairs"]["paired_baseline"],
                  tail_vs_original=stats["pairs"]["previous_baseline"], per_shot_sha256=write_shots(rows, seeds, arms))
    ev.save(OUT / "summary.json", report)
    ev.save(OUT / "evaluation_progress.json", dict(stage="complete", summary_sha256=ev.digest(OUT/"summary.json")))
    print(methods, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-baseline", action="store_true")
    run(parser.parse_args().check_baseline)
