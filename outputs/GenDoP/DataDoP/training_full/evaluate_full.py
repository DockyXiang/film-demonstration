"""Held-out free generation, source-cluster comparisons, and a local four-arm report."""
import argparse
import csv
import hashlib
import html
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
PILOT = DATA.parent / "pilot1200"
METRIC_DIR = DATA.parent / "motion_gallery/metrics"
OUT = ROOT / "evaluation"
MANIFEST = ROOT / "data/manifest.csv"
ARMS = ("baseline", "plain", "uniform", "selector")
LABELS = dict(baseline="原始 GenDoP", plain="只用自身轨迹", uniform="32 条示范等权", selector="32 条示范由选择器加权")
SEED = 20261123
BATCH = 8
DRAWS = 4000
BACKBONE = "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab"
sys.path.insert(0, str(PILOT / "aligned/scripts"))
import evaluate_aligned as july


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def test_rows():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    sources = {s: {r["source_id"] for r in rows if r["split"] == s} for s in "ABT"}
    assert all(sources.values()) and len(set.union(*sources.values())) == sum(map(len, sources.values()))
    assert len(rows) == len(set(r["clip_id"] for r in rows)) == 28971
    return sorted((r for r in rows if r["split"] == "T"), key=lambda r: r["clip_id"])


def path_for(arm, key):
    return OUT / "rollouts" / arm / (key + ".npz")


def weights(arm):
    if arm == "baseline":
        assert digest(july.old.WEIGHTS) == BACKBONE
        return None, BACKBONE
    head = ROOT / "closedloop" / arm
    half = head / "models/half.pt"
    full = head / "round2/models/adapter.pt"
    payload = torch.load(half, weights_only=True, map_location="cpu")
    assert payload["residual_strength"] == .5 and payload["source_sha256"] == digest(full)
    a = july.load_adapter(half).requires_grad_(False).eval()
    b = july.load_adapter(full).state_dict()
    assert all(torch.equal(v, b[k] * .5 if k.startswith("correction.2.") else b[k])
               for k, v in a.state_dict().items())
    return a, digest(half)


def valid_cache(path, seed, fingerprint):
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as d:
        return (int(d["seed"]) == seed and str(d["protocol"]) == "july"
                and str(d["codec"]) == july.CODEC and str(d["checkpoint_sha256"]) == fingerprint)


def sample(arm):
    # Rows and image-only embeddings are sufficient. No test trajectory enters this branch.
    rows = test_rows()
    adapter, fingerprint = weights(arm)
    conf = dict(manifest=digest(MANIFEST), weight=fingerprint, root_seed=SEED, batch=BATCH,
                arms_protocol="july", topk=10)
    folder = OUT / "rollouts" / arm
    stamp = folder / "provenance.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != conf:
        raise ValueError(f"Different sampler provenance in {folder}")
    save(stamp, conf)
    model = july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    if adapter:
        adapter = adapter.cuda()
    elapsed = time.perf_counter()
    new = 0
    for start in range(0, len(rows), BATCH):
        group = rows[start:start+BATCH]
        keys = [r["clip_id"] for r in group]
        seeds = [july.old.stable_seed(k) for k in keys]
        paths = [path_for(arm, k) for k in keys]
        if not all(valid_cache(path, s, fingerprint) for path, s in zip(paths, seeds)):
            prompt = [r["movement"] for r in group]
            # Adapter normalizes again internally; use the exact stored per-shot feature, as in training.
            if adapter is not None:
                visual = []
                for r in group:
                    with np.load(DATA / "features" / (r["clip_id"] + ".npz")) as f:
                        v = f["visual"]
                    visual.append(v)
                batch_images = torch.from_numpy(np.stack(visual)).cuda()
            else:
                batch_images = None
            ids = july.rollout(model, prompt, seeds, "july", adapter, batch_images)
            for path, native, s in zip(paths, ids, seeds):
                july.store_rollout(path, native, "july", s, fingerprint)
            new += len(group)
        done = start + len(group)
        if start == 0 or done % 160 == 0 or done == len(rows):
            info = dict(arm=arm, done=done, total=len(rows), new=new, seconds=round(time.perf_counter()-elapsed, 2))
            save(OUT / (arm + "_progress.json"), info)
            print(info, flush=True)
    save(OUT / (arm + "_complete.json"), dict(info, **conf))


def reference(key):
    frames = json.loads((DATA / "shots" / key / "poses.json").read_text(encoding="utf-8-sig"))["frames"]
    out = np.array([f["transform_matrix"] for f in frames], dtype=np.float64)
    assert out.shape == (120, 4, 4) and np.isfinite(out).all()
    return out


def read_pred(arm, key, weight):
    path = path_for(arm, key)
    with np.load(path, allow_pickle=False) as f:
        assert str(f["checkpoint_sha256"]) == weight and str(f["protocol"]) == "july"
        assert int(f["seed"]) == july.old.stable_seed(key) and str(f["codec"]) == july.CODEC
        poses, status = july.decode(f["native_ids"], "july")
        assert str(f["status"]) == status
        if poses is not None:
            np.testing.assert_array_equal(f["normalized_c2w"], poses.astype("float32"))
    return poses, status


def interval(values, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    picks = np.random.default_rng(SEED).integers(0, len(unique), (DRAWS, len(unique)))
    bs = sums[picks].sum(1) / counts[picks].sum(1)
    return dict(delta=float(np.mean(values)), source_cluster_95ci=np.quantile(bs, [.025,.975]).tolist(),
                sources=len(unique), shots=len(values), lower_cost_shots=int(np.count_nonzero(values<0)))


def geometry(rows, fingerprints, per_clip_file="per_clip.csv"):
    records, methods, pairs = [], {}, {}
    arms = tuple(fingerprints)
    by_arm = {a:[] for a in arms}
    for r in rows:
        truth = reference(r["clip_id"])[::4]
        for arm in arms:
            pred, status = read_pred(arm, r["clip_id"], fingerprints[arm])
            m = july.old.geometry_metrics(pred, truth) if pred is not None else {}
            cost = m["position_ade"] + m["rotation_deg"]/180 if m else 6.
            d = dict(clip_id=r["clip_id"], source_id=r["source_id"], arm=arm, seed=july.old.stable_seed(r["clip_id"]),
                     status=status, objective=cost, **m)
            by_arm[arm].append(d)
            records.append(d)
    for arm, group in by_arm.items():
        valid = [r for r in group if r["status"] == "valid"]
        methods[arm] = dict(valid=len(valid), total=len(group), statuses=dict(Counter(r["status"] for r in group)),
            objective=float(np.mean([r["objective"] for r in group])),
            **{k:float(np.mean([r[k] for r in valid])) if valid else None for k in july.old.METRICS})
    sources = [r["source_id"] for r in rows]
    for i,a in enumerate(arms):
        for b in arms[:i]:
            diffs = np.array([x["objective"]-y["objective"] for x,y in zip(by_arm[a],by_arm[b])])
            pairs[a+"-"+b] = interval(diffs, sources)
    with (PILOT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        pilot_sources = {r["source_id"] for r in csv.DictReader(f) if r["split"] == "T"}
    source_subsets = {}
    for label, in_pilot in (("previous_test_sources", True), ("new_test_sources", False)):
        subset = [i for i,s in enumerate(sources) if (s in pilot_sources)==in_pilot]
        if subset:
            source_subsets[label] = dict(shots=len(subset), sources=len({sources[i] for i in subset}),
                mean_objective={a:float(np.mean([by_arm[a][i]["objective"] for i in subset])) for a in arms})
    output = OUT / per_clip_file
    temp = output.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["clip_id","source_id","arm","seed","status","objective",*july.old.METRICS])
        writer.writeheader()
        writer.writerows(records)
    temp.replace(output)
    return dict(methods=methods, paired=pairs, source_subsets=source_subsets, shots=len(rows), sources=len(set(sources)),
                source_bootstrap_draws=DRAWS, root_seed=SEED, alpha=.5, checkpoint_sha256=fingerprints,
                manifest_sha256=digest(MANIFEST), objective="Average normalized position error plus mean SO(3) rotation error in degrees / 180; failure costs 6.")


def report(result, primary_only=False):
    def table(head, body):
        def row(cells, tag):
            return "<tr>"+"".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in cells)+"</tr>"
        return "<table><thead>"+row(head,"th")+"</thead><tbody>"+''.join(row(x,"td") for x in body)+"</tbody></table>"
    methods = result["methods"]
    def fmt(x, digits):
        return "—" if x is None else f"{x:.{digits}f}"
    data = [[LABELS[a], f'{m["valid"]}/{m["total"]}', fmt(m["position_ade"],4), fmt(m["rotation_deg"],2), fmt(m["objective"],5)] for a,m in methods.items()]
    title = "完整方案与原版 GenDoP 的对照结果" if primary_only else "全量 DataDoP 训练结果"
    body = f"<h1>{title}</h1>"
    body += f'<p>测试集含 {result["shots"]:,} 个镜头，来自 {result["sources"]:,} 个独立于训练与反馈集的来源。采样根种子为 {result["root_seed"]}，同一镜头的各模型共用随机种子。原版输入为镜头指令，适配器另读取本镜头的首帧特征。所有组推理时均脱离示范库，适配器的残差强度为 0.5。</p>'
    body += "<h2>轨迹误差</h2>"+table(["模型","有效／尝试","位置误差 ↓","朝向误差（°）↓","综合代价 ↓"],data)
    body += "<p>综合代价为平均位置误差加平均朝向误差除以 180。无效轨迹计 6，位置与朝向分项按各自的有效输出统计。</p>"
    data = []
    for name,p in result["paired"].items():
        a,b = name.split("-")
        lo,hi = p["source_cluster_95ci"]
        data.append([f'{LABELS[a]} 减 {LABELS[b]}', f'{p["delta"]:+.5f}', f'[{lo:+.5f}, {hi:+.5f}]'])
    body += "<h2>综合代价配对差</h2>"+table(["同一镜头配对比较","平均差","按来源重采样的 95% 区间"],data)
    body += "<p>负值表示左侧模型的代价较低。每次按来源重采样并保留该来源的全部镜头，4,000 次。均值按镜头加权。每组包含一次训练和每个镜头一次生成。</p>"
    messages = []
    for key in ("uniform-plain","selector-uniform","selector-baseline"):
        if key not in result["paired"]:
            continue
        a,b = key.split("-")
        pair = result["paired"][key]
        lo,hi = pair["source_cluster_95ci"]
        direction = "低于" if pair["delta"] < 0 else "高于" if pair["delta"] > 0 else "等于"
        evidence = "区间覆盖零，数据同时容许两种方向" if lo <= 0 <= hi else "整个区间均低于零" if hi < 0 else "整个区间均高于零"
        messages.append(f'<li>{LABELS[a]}的平均综合代价{direction}{LABELS[b]}，差值为 {pair["delta"]:+.5f}，{evidence}。</li>')
    body += "<ul>"+"".join(messages)+"</ul>"
    four = result.get("four_metrics")
    if four:
        data = [[LABELS[a], f'{m["f1"]:.4f}', f'{m["clatr_clip"]:.2f}', f'{m["coverage"]:.1%}', f'{m["clatr_fid"]:.2f}'] for a,m in four["methods"].items()]
        body += "<h2>GenDoP 四项指标</h2>"+table(["模型","运动标签 F1 ↑","CLaTr-CLIP ↑","Coverage ↑","CLaTr-FID ↓"],data)
        body += "<p>F1 衡量重建轨迹的运动标签一致性，按真实标签频数加权。CLaTr-CLIP 是文本与生成轨迹嵌入的平均余弦相似度乘 100，再截断到非负值。Coverage 衡量有生成轨迹落入近邻范围的真实轨迹占比。CLaTr-FID 衡量两组轨迹嵌入分布的差异。</p>"
        body += f'<p>参与比较的模型共同可评分镜头为 {four["scored_shots"]:,}/{result["shots"]:,}。提前终止的短序列沿用官方静止轨迹回退。其他无法解码的镜头从本次比较的所有模型中同步排除。覆盖率按五组镜头计算，CLaTr 评估器固定种子 42。各组静止回退数量为 '+ "、".join(f"{LABELS[a]} {n}" for a,n in four["fallback_counts"].items())+"。</p>"
    else:
        body += "<p>四项 CLaTr 指标待计算。</p>"
    doc = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>body{font:16px/1.55 system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#25302f}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;border-bottom:1px solid #cedbd8;padding:.45em .6em}th{background:#e8eeeb}p{color:#3d4b47}</style>'+body+'</html>'
    output = OUT / ("主方案对照结果.html" if primary_only else "四组结果.html")
    temp = output.with_suffix(".tmp")
    temp.write_text(doc,encoding="utf-8")
    temp.replace(output)


def score(primary_only=False):
    rows = test_rows()
    arms = ("baseline", "selector") if primary_only else ARMS
    per_clip_file = "selector_vs_baseline_per_clip.csv" if primary_only else "per_clip.csv"
    fingerprints = {a:weights(a)[1] for a in arms}
    result = geometry(rows, fingerprints, per_clip_file)
    save(OUT / ("selector_vs_baseline_geometry.json" if primary_only else "geometry_summary.json"), result)
    report(result, primary_only)
    from metric_full import official_metrics
    result["four_metrics"] = official_metrics(rows, fingerprints, per_clip_file)
    report(result, primary_only)
    save(OUT / ("selector_vs_baseline.json" if primary_only else "summary.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("sample","score"))
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--primary-only", action="store_true", help="Compare baseline and selector only")
    args = parser.parse_args()
    if args.action == "sample":
        if args.primary_only:
            parser.error("--primary-only is for score")
        if not args.arm:
            parser.error("sample requires --arm")
        sample(args.arm)
    else:
        score(args.primary_only)
