"""Validate the feedback-selected rotation checkpoint on the original held-out B sources."""
import argparse
import html
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.append(str(Path(__file__).resolve().parents[5]))
from writer_lock import lock_writer

OUT = Path(__file__).resolve().parent
NEW = OUT.parent
FOLLOW = NEW.parent
PAPER = FOLLOW / "paper_metrics"
ROLLOUT = OUT / "rollouts"
sys.path.insert(0, str(FOLLOW))
import calibrate_strengths as cal
from metric_full import enc, encode_set

val, ev = cal.val, cal.ev


def read_rollouts(arm, path, ids, seeds, sources, baseline):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], ids)
        if arm == "baseline":
            np.testing.assert_array_equal(data["seeds"], seeds[:, 0])
            np.testing.assert_array_equal(data["costs"], baseline[:, 0])
            if int(data["root"]) != val.ROOTS[0]:
                raise ValueError("Baseline seed root mismatch")
            costs = baseline
            native, lengths = data["native"], data["lengths"]
        else:
            np.testing.assert_array_equal(data["sources"], sources)
            np.testing.assert_array_equal(data["seeds"], seeds)
            np.testing.assert_array_equal(data["baseline"], baseline)
            np.testing.assert_array_equal(data["alphas"], [.5])
            costs = data["costs"]
            native, lengths = data["native"][:, 0], data["lengths"][:, 0]
    assert costs.shape == (len(ids), 3) and np.isfinite(costs).all()
    assert native.shape == (len(ids), 301) and lengths.shape == (len(ids),)
    poses = {}
    for key, tokens, n in zip(ids, native, lengths, strict=True):
        assert 0 < n <= 301 and (tokens[n:] == -1).all()
        assert ((tokens[:n] >= 0) & (tokens[:n] < 260)).all()
        poses[key] = ev.july.decode(tokens[:n], "july")
    return costs, poses


def cumulative_turn(pose):
    rotations = pose[:, :3, :3]
    return float(np.rad2deg(Rotation.from_matrix(rotations[:-1].transpose(0, 2, 1) @ rotations[1:]).magnitude()).sum())


def geometry(truth, ids, arms, archive):
    ref_turn = np.asarray([cumulative_turn(ev.july.old.canonical(t, True)) for t in truth])
    quartiles = archive["quartiles"]
    low = quartiles["lowest_reference_quartile"]["reference_angle_deg_cutoff"]
    high = quartiles["highest_reference_quartile"]["reference_angle_deg_cutoff"]
    np.testing.assert_allclose(np.quantile(ref_turn, [.25, .75]), [low, high], atol=1e-9, rtol=0)
    groups = {"all": np.ones(len(ids), dtype=bool), "low": ref_turn <= low, "high": ref_turn >= high}
    assert groups["low"].sum() == groups["high"].sum() == 331
    measured = {}
    for name, (costs, poses) in arms.items():
        values = np.full((len(ids), 3), np.nan)
        for i, (k, ref) in enumerate(zip(ids, truth, strict=True)):
            pred, status = poses[k]
            if pred is None:
                assert costs[i, 0] == 6.
                continue
            fields = ev.july.old.geometry_metrics(pred, ref)
            ade, degrees = fields["position_ade"], fields["rotation_deg"]
            assert abs(ade + degrees / 180. - costs[i, 0]) <= 1e-10, k
            values[i] = ade, degrees, cumulative_turn(ev.july.old.canonical(pred, False))
        measured[name] = values
    common = np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in measured.values()])
    result = {}
    for name, group in groups.items():
        keep = group & common
        assert keep.any()
        expected = ref_turn[keep]
        per_arm = {}
        for arm, v in measured.items():
            ade, degrees, gen_turn = v[keep].T
            per_arm[arm] = dict(mean_position_ade=float(ade.mean()), mean_orientation_error_deg=float(degrees.mean()),
                mean_turn_deg=float(gen_turn.mean()), median_turn_deg=float(np.median(gen_turn)),
                mean_per_shot_abs_turn_error_deg=float(np.abs(gen_turn - expected).mean()))
        result[name] = dict(count=int(group.sum()), common_valid=int(keep.sum()),
            reference_mean_turn_deg=float(expected.mean()), reference_median_turn_deg=float(np.median(expected)),
            methods=per_arm)
    if common.all():
        for group, old_group in (("low", "lowest_reference_quartile"), ("high", "highest_reference_quartile")):
            for arm in ("baseline", "event"):
                expected = quartiles[old_group]["median_total_rotation_deg"][arm]
                np.testing.assert_allclose(result[group]["methods"][arm]["median_turn_deg"], expected, atol=1e-9, rtol=0)
    return dict(draw_root=val.ROOTS[0], low_at_or_below_deg=low, high_at_or_above_deg=high, groups=result)


def selected_checkpoint():
    selection = NEW / "stage_eval/selection.json"
    item = cal.read(selection)
    paths = {"warmup": NEW / "warmup/models/selector.pt",
             **{f"round{n}": NEW / f"training/round{n}/models/adapter.pt" for n in (1, 2)}}
    checkpoint = paths[item["selected_stage"]]
    assert Path(item["checkpoint"]).resolve() == checkpoint.resolve()
    assert item["alpha"] == .5 and ev.digest(checkpoint) == item["checkpoint_sha256"]
    return item, checkpoint, ev.digest(selection)


def render(result=None):
    page = OUT / "结果.html"
    if result is None and page.exists():
        return
    sections = ["<h1>旋转幅度监督实验</h1>",
        "<p>三个训练阶段的权重在反馈集的 256 个镜头上比较。选定权重后，在来自 103 个独立来源的 1,321 个验证镜头上与原版 GenDoP、旧动作对齐版对照。两个适配器的推理强度均为 0.5。</p>"]
    if result is None:
        sections.append("<h2>等待正式结果</h2><p>完成阶段选择、轨迹生成和评分后，本页将显示四项论文指标、几何误差和转角。</p>")
    else:
        def table(headers, rows):
            def row(items, tag):
                return "<tr>" + "".join(f"<{tag}>{html.escape(str(item))}</{tag}>" for item in items) + "</tr>"
            return "<table><thead>" + row(headers, "th") + "</thead><tbody>" + "".join(row(v, "td") for v in rows) + "</tbody></table>"
        stages = {"warmup": "真实前缀训练结束", "round1": "闭环第一轮结束", "round2": "闭环第二轮结束"}
        labels = {"baseline":"原版 GenDoP", "event":"旧动作对齐版", "anchor":"旋转幅度监督版"}
        paper, groups = result["paper"], result["first_draw_geometry"]["groups"]
        by_arm, geometry_rows, turn_rows = [], [], []
        for key, label in labels.items():
            s, g = paper["methods"][key], result["geometry_three_draws"][key]
            by_arm.append([label, f'{s["f1"]:.4f}', f'{s["clatr_clip"]:.3f}', f'{s["coverage"]:.4f}', f'{s["clatr_fid"]:.3f}'])
            wins = "基准" if key == "baseline" else f'{g["strict_shot_wins"]}/{g["shot_count"]}（{g["strict_shot_win_fraction"]:.2%}）'
            geometry_rows.append([label, f'{g["mean_cost"]:.5f}', wins])
            turn_rows.append([label, *(f'{groups[k]["methods"][key]["median_turn_deg"]:.2f}°' for k in ("low","high")),
                              *(f'{groups[k]["methods"][key]["mean_per_shot_abs_turn_error_deg"]:.2f}°' for k in ("low","high"))])
        sections.extend([f'<p>入选权重为{stages[result["selected_stage"]]}的检查点。</p>', "<h2>论文四项指标</h2>",
            f'<p>采用预先固定的第一个生成种子，每镜头一条轨迹。三组共同可评分镜头数为 {paper["scored"]:,}。</p>',
            table(["模型","运动 F1 ↑","文本匹配 CLaTr-CLIP ↑","覆盖率 ↑","CLaTr-FID ↓"], by_arm),
            "<h2>逐镜头几何误差</h2><p>各模型使用相同的三组种子。对每个镜头先取三次生成的平均误差，再统计误差严格低于原版的镜头数。综合误差为位置 ADE 加上以度计的朝向误差除以 180。</p>",
            table(["模型","平均综合误差 ↓","胜过原版的镜头"], geometry_rows),
            "<h2>小转角与大转角</h2>",
            f'<p>按参考轨迹累计转角取最低和最高四分之一。两组参考中位数为 {groups["low"]["reference_median_turn_deg"]:.2f}° 和 {groups["high"]["reference_median_turn_deg"]:.2f}°。使用第一个种子的共同有效轨迹，小转角 {groups["low"]["common_valid"]} 个，大转角 {groups["high"]["common_valid"]} 个。逐镜头绝对误差比较每个生成镜头与其自身参考的累计转角。</p>',
            table(["模型","小转角组中位数","大转角组中位数","小转角组平均绝对误差 ↓","大转角组平均绝对误差 ↓"], turn_rows),
            '<p><a href="summary.json">完整验证数据</a> · <a href="../stage_eval/selection.json">反馈集阶段选择</a></p>'])
    document = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>旋转幅度监督实验</title>'
        '<style>body{max-width:920px;margin:2rem auto;padding:0 1rem;color:#162735;font:16px/1.65 system-ui}h2{margin-top:2rem}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:.45em .85em;border-bottom:1px solid #d2dedf;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}thead{background:#edf3f4}a{color:#12596d}</style>'
        + "".join(sections) + "</html>")
    tmp = page.with_suffix(".html.part")
    tmp.write_text(document, encoding="utf-8")
    tmp.replace(page)


def main(check_only):
    rows, seeds, baseline, padding = cal.data(False)
    ids = [r["clip_id"] for r in rows]
    sources = [r["source_id"] for r in rows]
    assert padding == 0 and len(set(ids)) == len(ids) == 1321 and len(set(sources)) == 103
    previous = cal.read(PAPER / "scores.json")
    rotation = cal.read(PAPER / "rotation_amplitude_diagnostic.json")
    assert previous["sample_root"] == val.ROOTS[0] and previous["evaluator_seed"] == enc.RNG_SEED
    assert previous["model_sha256"] == enc.HASH
    assert previous["included_shot_ids_sha256"] == val.hash_json(ids)
    assert previous["seeds_sha256"] == val.hash_json(seeds[:, 0].tolist())
    assert previous["common_support_excluded"] == 0 and previous["scored_shots"] == len(ids)
    old = FOLLOW / "validation/event"
    old_protocol = cal.read(old / "protocol.json")
    assert old_protocol["backbone"] == ev.BACKBONE and old_protocol["raw_checkpoint_sha256"] == previous["raw_checkpoints"]["event"]
    assert old_protocol["manifest_sha256"] == ev.digest(ev.MANIFEST)
    assert val.hash_json(old_protocol) == cal.read(old / "summary.json")["protocol_sha256"]
    files = {"baseline": PAPER / "baseline_native.npz", "event": old / "results.npz"}
    fingerprints = {k: ev.digest(p) for k, p in files.items()}
    assert all(fingerprints[k] == previous["generation_file_sha256"][k] == rotation["generation_file_sha256"][k] for k in files)
    assert fingerprints["event"] == cal.read(old / "summary.json")["results_sha256"]
    arms = {k: read_rollouts(k, p, ids, seeds, sources, baseline) for k, p in files.items()}
    assert all(poses[i][1] == "valid" for _, poses in arms.values() for i in ids)
    truth = [ev.reference(k)[::4] for k in ids]
    if check_only:
        first = geometry(truth, ids, arms, rotation)
        render()
        print("Verified original and event cohorts, all three seeds, file fingerprints, and first-draw geometry.", flush=True)
        print("Reference L/H groups:", first["groups"]["low"]["count"], first["groups"]["high"]["count"], flush=True)
        return
    selection, checkpoint, selection_hash = selected_checkpoint()
    ROLLOUT.mkdir(parents=True, exist_ok=True)
    cal.run(argparse.Namespace(stage="validation", checkpoint=checkpoint, alpha=.5), ROLLOUT, False)
    run_summary = cal.read(ROLLOUT / "summary.json")
    assert cal.read(ROLLOUT / "protocol.json")["raw_checkpoint_sha256"] == selection["checkpoint_sha256"]
    new_file = ROLLOUT / "results.npz"
    fingerprints["anchor"] = ev.digest(new_file)
    assert fingerprints["anchor"] == run_summary["results_sha256"]
    summary_path = OUT / "summary.json"
    if summary_path.is_file():
        done = cal.read(summary_path)
        if (done["selection_sha256"], done["rollout_files_sha256"]) != (selection_hash, fingerprints):
            raise ValueError("Saved results disagree with the selected checkpoint or its rollouts")
        render(done)
        print("Verified completed held-out evaluation.", flush=True)
        return
    arms["anchor"] = read_rollouts("anchor", new_file, ids, seeds, sources, baseline)
    first = geometry(truth, ids, arms, rotation)
    costs = np.stack([arm[0] for arm in arms.values()])
    stats = val.statistics(costs, sources, val.ROOTS)
    geometry_summary = {arm: dict(mean_cost=float(c.mean()), strict_shot_wins=int((c.mean(1) < baseline.mean(1)).sum()),
        shot_count=len(rows), strict_shot_win_fraction=float((c.mean(1) < baseline.mean(1)).mean())) for arm, c in zip(arms, costs)}
    status = {k: {name: p[k][1] for name, (_, p) in arms.items()} for k in ids}
    accepted = {"valid", "early_eos_or_wrong_length"}
    keep = [r for r in rows if set(status[r["clip_id"]].values()) <= accepted]
    assert len(keep) >= 20
    complete = len(keep) == len(rows)
    # On the complete archived cohort, the reference, captions and prediction RNG are identical.
    # If a new decode fails beyond the official early-EOS fallback, rerun all arms on the shared subset.
    weights = {name: previous["raw_checkpoints"][name] for name in ("baseline", "event")} if not complete else {}
    weights["anchor"] = selection["checkpoint_sha256"]
    def prediction(arm, key, digest):
        assert weights[arm] == digest
        return arms[arm][1][key]
    scored, fallback = encode_set(keep, weights, status, prediction, ev.reference, OUT)
    if complete:
        scored = {**{k: previous["methods"][k] for k in ("baseline", "event")}, **scored}
        fallback = {**{k: previous["fallback_counts"][k] for k in ("baseline", "event")}, **fallback}
    result = dict(split="B_validation", shots=len(rows), sources=len(set(sources)), draw_roots=val.ROOTS,
        selected_stage=selection["selected_stage"], alpha=.5, selection_sha256=selection_hash,
        checkpoint_sha256=selection["checkpoint_sha256"], rollout_files_sha256=fingerprints,
        id_sha256=val.hash_json(ids), all_seeds_sha256=val.hash_json(seeds.tolist()),
        geometry_three_draws=geometry_summary, first_draw_geometry=first,
        against_baseline=stats["pairs"]["paired_baseline"], against_event=stats["pairs"]["paired_previous"],
        paper=dict(scored=len(keep), scored_sources=len({r["source_id"] for r in keep}), draw_root=val.ROOTS[0],
            evaluator_sha256=enc.HASH, evaluator_seed=enc.RNG_SEED, methods=scored, fallback_counts=fallback,
            status_counts={name:dict(Counter(s[name] for s in status.values())) for name in arms},
            excluded={k:v for k,v in status.items() if not set(v.values()) <= accepted},
            included_id_sha256=val.hash_json([r["clip_id"] for r in keep]), reuse_prior_baselines_on_identical_support=complete))
    ev.save(summary_path, result)
    render(result)
    print("Selected", result["selected_stage"], "held-out metrics", scored, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify archives and geometry on CPU only")
    args = parser.parse_args()
    with (OUT / "writer.lock").open("a+b") as lock:
        if lock.seek(0, 2) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        lock_writer(lock.fileno())
        main(args.check)
