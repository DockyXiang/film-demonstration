"""Three-seed paired validation of the original and two adapted generators."""
import argparse
import base64
import csv
import hashlib
import html
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evaluate_full as ev

ARMS = ("baseline", "previous", "paired")
LABEL = {"baseline": "原版 GenDoP", "previous": "原完整方案", "paired": "改进版"}
ROOTS = (20261124011, 20261124012, 20261124013)
TEST_ROOTS = (20261124021, 20261124022, 20261124023)
BATCH = 16
BOOT = 4000
BOOT_SEED = 20261124014
TAIL = 0.1
GATE = ("通过评估需同时满足三个条件。改进版对原版的严格胜率，其按来源重采样的 95% 区间下限高于 50%。"
        "相对原完整方案的胜率增量，其区间下限高于零。改进版的平均误差不高于原版。")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seed_for(root, key):
    token = hashlib.sha256(f"paired-win-validation/{root}/{key}".encode()).digest()
    return int.from_bytes(token[:8], "big") & ((1 << 63) - 1)


def hash_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def encode_native(ids):
    return base64.b64encode(zlib.compress(np.asarray(ids, dtype="<i2").tobytes())).decode("ascii")


def decode_native(encoded):
    ids = np.frombuffer(zlib.decompress(base64.b64decode(encoded, validate=True)), dtype="<i2")
    if not (0 < len(ids) <= 301) or np.any((ids < 0) | (ids >= 260)):
        raise ValueError("保存的原始生成序列不合法")
    return ev.july.decode(ids, "july")


def sample(rows, contract, adapters, out):
    model = ev.july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    roots = contract["roots"]
    arms = tuple(adapters)
    totals = len(rows) * len(roots) * len(arms)
    costs = np.empty((len(arms), len(rows), len(roots)), dtype=np.float64)
    invalid = {arm: 0 for arm in arms}
    contract_id = hash_json(contract)
    done = 0
    for index, arm in enumerate(arms):
        for repeat, root in enumerate(roots):
            for start in range(0, len(rows), BATCH):
                batch = rows[start:start + BATCH]
                ids = [r["clip_id"] for r in batch]
                seeds = [seed_for(root, key) for key in ids]
                path = out / "batches" / arm / str(root) / f"{start:06}.json"
                if not path.exists():
                    images = None
                    if adapters[arm] is not None:
                        pixels = []
                        for key in ids:
                            with np.load(ev.DATA / "features" / (key + ".npz"), allow_pickle=False) as f:
                                pixels.append(f["visual"])
                        images = torch.from_numpy(np.stack(pixels)).cuda()
                    sequences = ev.july.rollout(model, [r["movement"] for r in batch],
                                                seeds, "july", adapters[arm], images)
                    records = []
                    for key, seq in zip(ids, sequences, strict=True):
                        pose, status = ev.july.decode(seq, "july")
                        if pose is None:
                            cost = 6.0
                        else:
                            metrics = ev.july.old.geometry_metrics(pose, ev.reference(key)[::4])
                            cost = metrics["position_ade"] + metrics["rotation_deg"] / 180
                        record = {"cost": cost, "status": status}
                        if contract["split"] == "test" and root == roots[0]:
                            record["native"] = encode_native(seq)
                        records.append(record)
                    ev.save(path, dict(contract=contract_id, arm=arm, ids=ids, seeds=seeds, records=records))
                cache = read(path)
                if (cache["contract"], cache["arm"], cache["ids"], cache["seeds"]) != (contract_id, arm, ids, seeds):
                    raise ValueError(f"缓存配置或镜头顺序不匹配 {path}")
                records = cache["records"]
                if len(records) != len(ids) or not all(np.isfinite(r["cost"]) for r in records):
                    raise ValueError(f"无效缓存 {path}")
                costs[index, start:start + len(batch), repeat] = [r["cost"] for r in records]
                invalid[arm] += sum(r["status"] != "valid" for r in records)
                done += len(batch)
                ev.save(out / "progress.json", dict(stage=contract["split"], arm=arm, root=root, done=done, total=totals))
                if start % (BATCH * 8) == 0 or start + len(batch) == len(rows):
                    print(f"{arm} {root} {done}/{totals}", flush=True)
    return costs, invalid


def published_scores(rows, contract, out):
    from metric_full import enc, encode_set
    root = contract["roots"][0]
    expected = hash_json(contract)
    all_poses, statuses = {}, {r["clip_id"]: {} for r in rows}
    for arm in ARMS:
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            path = out / "batches" / arm / str(root) / f"{start:06}.json"
            data = read(path)
            ids = [r["clip_id"] for r in batch]
            if (data["arm"], data["contract"], data["ids"], data["seeds"]) != (
                    arm, expected, ids, [seed_for(root, k) for k in ids]):
                raise ValueError(f"四指标缓存与协议不匹配 {path}")
            for key, rec in zip(ids, data["records"], strict=True):
                pose, status = decode_native(rec["native"])
                if status != rec["status"]:
                    raise ValueError(f"轨迹解码状态不匹配 {key}")
                all_poses[arm, key] = (pose, status)
                statuses[key][arm] = status
    accepted = {"valid", "early_eos_or_wrong_length"}
    keep = [r for r in rows if set(statuses[r["clip_id"]].values()) <= accepted]
    if len(keep) < 20:
        raise ValueError("四指标的共同可评镜头不足 20 个")
    def prediction(arm, key, weight):
        if weight != contract["weights"][arm]:
            raise ValueError("四指标使用了错误的模型权重")
        return all_poses[arm, key]
    methods, fallbacks = encode_set(keep, contract["weights"], statuses, prediction, ev.reference, out / "published")
    return dict(sample_root=root, evaluator_seed=enc.RNG_SEED, model_sha256=enc.HASH, methods=methods,
                scored_shots=len(keep), scored_sources=len({r["source_id"] for r in keep}),
                scored_shots_by_source=dict(Counter(r["source_id"] for r in keep)),
                excluded_ids_and_statuses={k:s for k,s in statuses.items() if not set(s.values()) <= accepted},
                fallback_counts=fallbacks, common_support_excluded=len(rows)-len(keep),
                included_shot_ids_sha256=hash_json([r["clip_id"] for r in keep]),
                protocol="Released Movement CLaTr; shared prediction noise; 5 ordered folds, k=3, weighted movement F1.")


def statistics(costs, sources, roots):
    baseline, previous, paired = costs
    assert costs.shape == (3, len(sources), len(roots)) and np.isfinite(costs).all()
    unique, groups = np.unique(sources, return_inverse=True)
    counts = np.bincount(groups)
    draws = np.random.default_rng(BOOT_SEED).integers(len(unique), size=(BOOT, len(unique)))
    denominators = counts[draws].sum(axis=1)

    def interval(per_shot):
        values = np.asarray(per_shot, dtype=np.float64)
        assert values.shape == groups.shape
        totals = np.bincount(groups, weights=values)
        distribution = totals[draws].sum(axis=1) / denominators
        return dict(mean=float(values.mean()), source_cluster_95ci=np.quantile(distribution, [.025, .975]).tolist())

    def compare(lhs, rhs):
        delta = lhs - rhs
        return dict(win=interval((delta < 0).mean(axis=1)),
                    tie_count=int(np.sum(delta == 0)), win_count=int(np.sum(delta < 0)),
                    loss_count=int(np.sum(delta > 0)), cost_delta=interval(delta.mean(axis=1)),
                    mean_over_seeds_shot_win=interval(delta.mean(axis=1) < 0),
                    regression_above_threshold=interval((delta > TAIL).mean(axis=1)),
                    delta_quantiles={f"p{q}": float(np.percentile(delta, q)) for q in (10, 50, 90, 95)})

    pairs = dict(previous_baseline=compare(previous, baseline), paired_baseline=compare(paired, baseline),
                 paired_previous=compare(paired, previous))
    prev_wins = previous < baseline
    new_wins = paired < baseline
    win_gain = interval(new_wins.mean(axis=1) - prev_wins.mean(axis=1))
    passed = dict(majority=pairs["paired_baseline"]["win"]["source_cluster_95ci"][0] > .5,
                  improves_win_rate=win_gain["source_cluster_95ci"][0] > 0,
                  preserves_mean=pairs["paired_baseline"]["cost_delta"]["mean"] <= 0)
    seed_results = []
    for i, root in enumerate(roots):
        seed_results.append(dict(seed=root, previous_win=float(prev_wins[:, i].mean()),
                                 paired_win=float(new_wins[:, i].mean()),
                                 paired_minus_baseline=float((paired[:, i] - baseline[:, i]).mean()),
                                 paired_minus_previous=float((paired[:, i] - previous[:, i]).mean())))
    by_source = {}
    for index, source in enumerate(unique):
        mask = groups == index
        by_source[str(source)] = dict(shots=int(mask.sum()), previous_wins=int(prev_wins[mask].sum()),
                                      paired_wins=int(new_wins[mask].sum()), pairs=int(mask.sum()*len(roots)),
                                      previous_win_rate=float(prev_wins[mask].mean()),
                                      paired_win_rate=float(new_wins[mask].mean()),
                                      mean_cost=dict(zip(ARMS, costs[:,mask,:].mean(axis=(1,2)).tolist())))
    return dict(shots=len(sources), sources=len(unique), seed_pairs=int(new_wins.size), draws=BOOT,
                bootstrap_seed=BOOT_SEED, regression_threshold=TAIL, pairs=pairs, win_gain=win_gain,
                mean_cost=dict(zip(ARMS, costs.mean(axis=(1, 2)).tolist())),
                per_seed=seed_results, by_source=by_source, gate={"checks": passed, "passed": all(passed.values())})


def render(result):
    def band(stat, as_rate=False):
        spec = ".2%" if as_rate else ".5f"
        n = format(stat["mean"], spec)
        bounds = "，".join(format(x, spec) for x in stat["source_cluster_95ci"])
        return f"{n} [{bounds}]"

    def table(headers, data):
        def row(values, tag):
            return "<tr>" + "".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in values) + "</tr>"
        return "<table>" + row(headers, "th") + "".join(row(x, "td") for x in data) + "</table>"

    rows = []
    for left, right in (("previous", "baseline"), ("paired", "baseline"), ("paired", "previous")):
        p = result["pairs"][left + "_" + right]
        rows.append([f"{LABEL[left]} 对 {LABEL[right]}", band(p["win"], True), band(p["cost_delta"]),
                     band(p["mean_over_seeds_shot_win"], True), band(p["regression_above_threshold"], True)])
    test = result["contract"]["split"] == "test"
    title = "改进版配对测试" if test else "改进版配对验证"
    status = "达到预设条件" if result["gate"]["passed"] else "未达到预设条件"
    body = f"<h1>{title}</h1><h2>{status}</h2><p>{GATE}</p>"
    gain = result["win_gain"]
    lo, hi = gain["source_cluster_95ci"]
    body += (f"<p>相对原完整方案，改进版战胜原版 GenDoP 的比例变化为 {100 * gain['mean']:+.2f} 个百分点"
             f"（95% 区间 [{100 * lo:+.2f}，{100 * hi:+.2f}]）。</p>")
    cohort = "测试集 T" if test else "反馈集 B 留出的验证集"
    context = ("历史实验已报告过此测试集上的原版与原完整方案结果。本轮在验证通过后按预设的三个新种子测试。"
               if test else "改进版的预训练和两轮续训均将这些来源留作验证。原完整方案的历史训练使用过整个 B 集。")
    body += (f"<p>{cohort}的 {result['shots']:,} 个镜头来自 {result['sources']} 个来源，每个镜头采样"
             f" 3 次，每次三个模型共用随机种子，共 {result['seed_pairs']:,} 个配对。{context}</p>")
    body += table(["比较", "严格胜率", "平均综合误差差值", "按镜头先取三次均值的胜率", "误差增加超过 0.10 的比例"], rows)
    body += (f"<p>误差越低越好，严格胜率把持平记作未赢。方括号为按来源重采样 {BOOT:,} 次的 95% 区间。"
             "每次抽取来源后，保留该来源所有镜头和全部种子。无效轨迹计误差 6。</p>")
    body += table(["模型", "平均综合误差", "无效轨迹数"],
                  [[LABEL[a], f"{result['mean_cost'][a]:.5f}", result["invalid"][a]] for a in ARMS])
    if "four_metrics" in result:
        four = result["four_metrics"]
        body += "<h2>GenDoP 四项指标</h2>"
        body += (f"<p>采用测试中预设的第一个根种子 {four['sample_root']}。三个模型都可评的镜头"
                 f"有 {four['scored_shots']:,} 个，来自 {four['scored_sources']} 个来源。论文指标独立报告。"
                 "提前终止沿用静止轨迹回退，其他解码失败在所有组中同步剔除。</p>")
        body += table(["模型", "运动标签 F1 ↑", "CLaTr-CLIP ↑", "Coverage ↑", "CLaTr-FID ↓", "静止回退数"],
                      [[LABEL[a], f"{s['f1']:.4f}", f"{s['clatr_clip']:.2f}",
                        f"{s['coverage']:.2%}", f"{s['clatr_fid']:.2f}", four["fallback_counts"][a]]
                       for a, s in four["methods"].items()])
    body += "<h2>三个采样种子</h2>"
    body += table(["根种子", "原完整方案对原版胜率", "改进版对原版胜率", "改进版减原版误差"],
                  [[r["seed"], f"{r['previous_win']:.2%}", f"{r['paired_win']:.2%}",
                    f"{r['paired_minus_baseline']:+.5f}"] for r in result["per_seed"]])
    return (f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>'
            '<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui}'
            'table{border-collapse:collapse}th,td{padding:6px 10px;border-bottom:1px solid #ccd3ce;text-align:left}</style>'
            + body + "</html>")


def main(test=False):
    from pair_data import partition
    a, fit, validation = partition()
    split = "test" if test else "validation"
    out = HERE / split
    roots = TEST_ROOTS if test else ROOTS
    rows = validation
    ancestors = a + fit
    if test:
        old_result = read(HERE / "validation/summary.json")
        if not old_result["gate"]["passed"]:
            raise ValueError("验证集未达到运行测试的预设条件")
        with ev.MANIFEST.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "T"]
        assert len(rows) == 4828
        ancestors = ancestors + validation
    rows = sorted(rows, key=lambda r: r["clip_id"])
    if not rows or any(r["split"] != ("T" if test else "B") for r in rows):
        raise ValueError("配对评测的镜头分组有误")
    if {r["source_id"] for r in rows} & {r["source_id"] for r in ancestors}:
        raise ValueError("抽取的评测镜头存在来源重叠")
    if len(rows) != len({r["clip_id"] for r in rows}):
        raise ValueError("验证镜头有重复")
    half = HERE / "training/models/half.pt"
    new_sha = ev.digest(half)
    payload = torch.load(half, map_location="cpu", weights_only=True)
    if payload["residual_strength"] != .5:
        raise ValueError("新模型的推理强度必须为 0.5")
    base, base_sha = ev.weights("baseline")
    previous, old_sha = ev.weights("selector")
    adapters = dict(baseline=base, previous=previous.cuda(), paired=ev.july.load_adapter(half).requires_grad_(False).eval().cuda())
    config = dict(version=1, split=split, protocol="july", codec=ev.july.CODEC, alpha=.5, batch=BATCH, roots=list(roots),
                  manifest_sha256=ev.digest(ev.MANIFEST), cohort_sha256=hash_json(rows),
                  weights=dict(baseline=base_sha, previous=old_sha, paired=new_sha),
                  code_sha256=ev.digest(Path(__file__)), gate=GATE)
    if test:
        old_contract = old_result["contract"]
        if any(old_contract[k] != config[k] for k in ("weights", "code_sha256", "gate", "manifest_sha256")):
            raise ValueError("本次测试的模型或协议与已通过的验证不一致")
    stamp = out / "protocol.json"
    if stamp.exists() and read(stamp) != config:
        raise ValueError("已有验证缓存与当前验证协议不一致")
    ev.save(stamp, config)
    costs, invalid = sample(rows, config, adapters, out)
    result = statistics(costs, [r["source_id"] for r in rows], roots)
    result.update(invalid=invalid, contract=config)
    if test:
        del adapters, previous
        torch.cuda.empty_cache()
        ev.save(out / "progress.json", dict(stage="published_metrics", done=costs.size, total=costs.size,
                                           detail="published/selector_vs_baseline_progress.json"))
        result["four_metrics"] = published_scores(rows, config, out)
    page = out / "结果.html"
    tmp = page.with_suffix(".tmp")
    tmp.write_text(render(result), encoding="utf-8")
    tmp.replace(page)
    ev.save(out / "summary.json", result)
    ev.save(out / "progress.json", dict(stage="complete", done=costs.size, total=costs.size, passed=result["gate"]["passed"]))
    print(f"{split} 结束。达到预设条件 {result['gate']['passed']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="运行预设通过条件后的 T 集评测")
    main(parser.parse_args().test)
