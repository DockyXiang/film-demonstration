"""Evaluate fixed July free rollouts, or generate one camera sequence with the trained adapter."""
import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT.parent
ALIGNED = PILOT / "aligned"
OUT = ROOT / "evaluation"
PRIOR = ALIGNED / "historical_eval"
CHECKPOINT = ROOT / "models/meta.pt"
sys.path.insert(0, str(ALIGNED / "scripts"))
import evaluate_aligned as july
from evaluate_aligned import old
sys.path.insert(0, str(PILOT / "token_audit"))
from make_historical_viewer import REASONS, align_and_pack, distance, make_page

MANIFEST_SHA = "08376a40462ca8a14add7f1a2a1d1f2db591054c95448cbc0c28d08cdfa76142"
FROZEN_SHA = "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab"
FORMER_SHA = "b3c3b2dba787f8b55fad8deb936542b49294b58b0a7de3596334702f8ffed0b2"
PRIOR_CSV_SHA = "8d316f334e7faa39a01aefc5065d1c1f6a2cddb4bcf2a41cda9ddde051162c50"
METHODS = ("baseline", "previous", "closedloop")
METRICS = (*old.METRICS, "optical_axis_deg")


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def archive(method, key, evaluation=OUT):
    if method == "closedloop":
        return evaluation / "rollouts/closedloop" / (key + ".npz")
    if method == "unscaled":
        return OUT / "rollouts/closedloop" / (key + ".npz")
    arm = "meta" if method == "previous" else "baseline"
    return PRIOR / "rollouts" / arm / (key + ".npz")


def verify_inputs(rows):
    assert sha(PILOT / "data/manifest.csv") == sha(ALIGNED / "data/manifest.csv") == MANIFEST_SHA
    assert sha(old.WEIGHTS) == FROZEN_SHA
    assert sha(ALIGNED / "models/meta.pt") == FORMER_SHA
    assert sha(PRIOR / "per_clip.csv") == PRIOR_CSV_SHA
    assert len(rows) == len({r["clip_id"] for r in rows}) == len({r["source_id"] for r in rows}) == 200
    with (PRIOR / "per_clip.csv").open(encoding="utf-8-sig", newline="") as f:
        history = {(r["clip_id"], r["method"]):r for r in csv.DictReader(f)}
    checked = Counter()
    for row in rows:
        key = row["clip_id"]
        for method, fingerprint in [("baseline", FROZEN_SHA), ("previous", FORMER_SHA)]:
            with np.load(archive(method, key), allow_pickle=False) as d:
                assert str(d["checkpoint_sha256"]) == fingerprint and str(d["protocol"]) == "july"
                assert str(d["codec"]) == july.CODEC and int(d["seed"]) == old.stable_seed(key)
                if method == "baseline":
                    with np.load(old.traj_path("baseline", key)) as raw:
                        np.testing.assert_array_equal(raw["raw_ids"], d["native_ids"])
                poses, status = july.decode(d["native_ids"], "july")
                rec = history[key, "baseline" if method == "baseline" else "meta"]
                assert status == str(d["status"]) == rec["status"]
                if poses is not None:
                    np.testing.assert_array_equal(poses.astype("float32"), d["normalized_c2w"])
                    metrics = old.geometry_metrics(d["normalized_c2w"], old.read_groundtruth(key))
                    np.testing.assert_allclose([metrics[m] for m in old.METRICS],
                                               [float(rec[m]) for m in old.METRICS], atol=1e-12, rtol=1e-12)
                checked[method] += 1
    return dict(manifest_sha256=MANIFEST_SHA, frozen_model_sha256=FROZEN_SHA, previous_adapter_sha256=FORMER_SHA,
                reference_scores_sha256=PRIOR_CSV_SHA, July_baseline_sequences_verified=checked["baseline"],
                previous_adapter_records_verified=checked["previous"], baseline_verified_vs_original_raw_ids=True)


def curve(gt, poses):
    pred = old.canonical(poses, False)
    pos, ang = distance(gt, pred)
    a, b = gt[:, :3, 2], pred[:, :3, 2]
    optical = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))
    return np.stack((pos, ang, optical))


def paired_interval(a, b, rows, fields):
    # T contains exactly one shot per source. Uniform paired shot resampling is source resampling.
    assert len(rows) == len({a[k]["source_id"] for k in rows})
    n = len(rows)
    draws = np.random.default_rng(old.SEED).integers(n, size=(4000, n))
    result = {}
    for field in fields:
        diffs = np.array([a[k][field] - b[k][field] for k in rows])
        result[field] = dict(mean_delta=float(diffs.mean()),
                             source_cluster_95ci=np.quantile(diffs[draws].mean(1), [0.025,0.975]).tolist(),
                             left_wins=int((diffs < 0).sum()), ties=int((diffs == 0).sum()))
    return result


def verify_endpoint(out, checkpoint, strength, audit):
    import torch
    source = july.load_adapter(CHECKPOINT)
    selected = july.load_adapter(checkpoint)
    original = source.state_dict()
    calibrated = selected.state_dict()
    assert original.keys() == calibrated.keys()
    head = {name for name, parameter in selected.named_parameters()
            if any(parameter is final for final in selected.correction[-1].parameters())}
    assert len(head) == 2
    for name in original:
        expected = torch.zeros_like(original[name]) if strength == 0 and name in head else original[name]
        assert torch.equal(calibrated[name], expected), name
    primary = old.read_json(OUT / "summary.json")
    assert primary["submitted_adapter_sha256"] == sha(CHECKPOINT)
    arm = "baseline" if strength == 0 else "closedloop"
    result = dict(residual_strength=strength, equivalent_to=arm, attempted=primary["test_count"],
                  methods={"calibrated":primary["methods"][arm]}, equivalent_rollouts=primary["test_count"],
                  equality_check="All stored parameter tensors verified exactly. Zero last affine weight and bias gives a zero residual on all inputs. Unit scale retains all original adapter tensors.",
                  source_sha256=sha(CHECKPOINT), checkpoint_sha256=sha(checkpoint), integrity=audit)
    old.save_json(out / "summary.json",result)
    print(result)


def summarize(rows, audit, out, checkpoint, strength):
    methods = (*METHODS, "unscaled") if strength != 1. else METHODS
    scores = {m:{} for m in methods}
    curves = {m:{} for m in methods}
    records = []
    ids = [r["clip_id"] for r in rows]
    fingerprint = sha(checkpoint)
    original_fingerprint = sha(CHECKPOINT)
    for row in rows:
        key = row["clip_id"]
        raw_gt = old.read_groundtruth(key)
        gt = old.canonical(raw_gt, True)
        series = {"truth":{"poses":align_and_pack(raw_gt, True)}}
        for method in methods:
            with np.load(archive(method, key, out), allow_pickle=False) as d:
                status = str(d["status"])
                assert int(d["seed"]) == old.stable_seed(key) and str(d["protocol"]) == "july"
                if method == "closedloop":
                    assert str(d["checkpoint_sha256"]) == fingerprint
                if method == "unscaled":
                    assert str(d["checkpoint_sha256"]) == original_fingerprint
                rec = dict(clip_id=key, source_id=row["source_id"], method=method, seed=int(d["seed"]),
                           status=status, objective_all=6.0, out_of_range_bins=int(d["out_of_range_bins"]))
                entry = dict(status=status)
                if status == "valid":
                    p = d["normalized_c2w"].astype("float64")
                    path = curve(gt, p)
                    rec.update(position_ade=float(path[0].mean()), rotation_deg=float(path[1].mean()),
                               position_fde=float(path[0,-1]), final_rotation_deg=float(path[1,-1]),
                               optical_axis_deg=float(path[2].mean()))
                    rec["objective_all"] = rec["position_ade"] + rec["rotation_deg"] / 180.
                    entry.update(poses=align_and_pack(p, False), ade=rec["position_ade"], angle=rec["rotation_deg"],
                                 position=path[0].round(5).tolist(), rotation=path[1].round(4).tolist())
                    curves[method][key] = path
                else:
                    entry["reason"] = REASONS.get(status, status)
            scores[method][key] = rec
            series[{"baseline":"baseline","previous":"plain","closedloop":"meta","unscaled":"uniform"}[method]] = entry
        caption = old.read_json(PILOT / "data/shots" / key / "caption.json")["Movement"]
        records.append(dict(clip=key, caption=caption, series=series))

    result = dict(protocol="July top-k=10, matched seeds and batch=8, 30 first-frame-aligned poses",
                  coordinate_units="Reference positions normalized by maximum shot displacement plus 1e-5; prediction uses decoded translation. Angles in degrees.",
                  objective="Mean position error + mean SO(3) angle / 180 degrees. Invalid rollout penalty 6.",
                  optical_axis="Angle between the predicted and reference optical axes; auxiliary metric invariant to roll around the optical axis.",
                  test_count=len(rows), submitted_adapter_sha256=fingerprint, residual_strength=strength,
                  integrity=audit, methods={}, paired={})
    with (out / "per_clip.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("clip_id","source_id","method","seed","status","out_of_range_bins","objective_all",*METRICS))
        writer.writeheader()
        for method, ss in scores.items():
            valid = list(curves[method])
            result["methods"][method] = dict(valid=len(valid), statuses=dict(Counter(s["status"] for s in ss.values())),
                average_valid={m:float(np.mean([ss[k][m] for k in valid])) for m in METRICS},
                average_objective_all=float(np.mean([s["objective_all"] for s in ss.values()])))
            writer.writerows(ss.values())
    for other in (m for m in methods if m != "closedloop"):
        a, b = scores["closedloop"], scores[other]
        common = [k for k in ids if k in curves["closedloop"] and k in curves[other]]
        entry = dict(common_valid=len(common), attempted=len(ids),
                     metrics=paired_interval(a,b,common,METRICS), all_attempts=paired_interval(a,b,ids,["objective_all"]))
        parts = {}
        for method in (other, "closedloop"):
            arr = np.stack([curves[method][k] for k in common]).mean(axis=0)
            parts[method] = {metric:dict(mean_by_third=values.reshape(3,10).mean(1).tolist(), mean_by_pose=values.tolist())
                             for metric,values in zip(("position","rotation_deg","optical_axis_deg"),arr)}
        entry["stage_means_same_clips"] = parts
        result["paired"]["closedloop-"+other] = entry
    old.save_json(out / "summary.json", result)

    page = make_page(records)
    substitutions = {
        "修正 Token 编号后的 3D 轨迹对比":"自生成前缀训练后的 3D 轨迹对比",
        "七月发布协议 3D 轨迹对比":"自生成前缀训练 3D 轨迹对比",
        'const ids=["truth","baseline","meta"];':'const ids=["truth","baseline","meta","plain"];',
        'meta:"完整方案（脱库）"':'meta:"自生成前缀＋整轨迹反馈"',
        'plain:"普通适配器"':'plain:"上一轮适配器"',
        '完整方案有效':'新适配器有效',
        '朝向差是两个相机旋转之间的夹角。':'朝向误差比较镜头的完整旋转，含滚转。影片参考轨迹记录了这次拍摄的选择。',
    }
    for before, after in substitutions.items():
        assert page.count(before) == 1, before
        page = page.replace(before, after)
    if strength != 1.:
        page = page.replace("自生成前缀＋整轨迹反馈", f"自生成前缀＋整轨迹反馈（残差强度 {strength:g}）")
        page = page.replace('const ids=["truth","baseline","meta","plain"];',
                            'const ids=["truth","baseline","meta","plain","uniform"];')
        page = page.replace('uniform:"均匀示范适配器"', 'uniform:"本轮未缩放适配器"')
    (out / "轨迹对比.html").write_text(page, encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--calibrated", action="store_true", help="use the adapter strength selected on B")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--text")
    ap.add_argument("--seed", type=int, default=old.SEED)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    out, checkpoint, strength = OUT, CHECKPOINT, 1.
    if args.calibrated:
        out = ROOT / "evaluation_calibrated"
        checkpoint = ROOT / "models/calibrated.pt"
        info = old.read_json(ROOT / "calibration_B/summary.json")
        assert info["split"] == "B" and info["selected_sha256"] == sha(checkpoint)
        strength = float(info["selected"])
    if args.text is not None:
        if args.image is None or args.output is None:
            ap.error("--text requires --image and --output")
        args.variant = "closedloop_calibrated" if args.calibrated else "closedloop"
        args.protocol = "july"
        return july.infer(args, checkpoint=checkpoint)
    rows = old.read_test()
    out.mkdir(parents=True, exist_ok=True)
    audit = verify_inputs(rows)
    old.save_json(out / "control_audit.json", audit)
    if args.audit_only:
        print(audit)
        return
    if args.calibrated and strength in (0., 1.):
        return verify_endpoint(out, checkpoint, strength, audit)
    if not args.summarize_only:
        model = old.build_model()
        consensus = july.reference_check(model, "july")
        old.save_json(out / "sampler_check.json", consensus)
        run = july.run_method(model, rows, "closedloop", "july", 8, out=out, checkpoint=checkpoint)
        old.save_json(out / "timing.json", run)
    result = summarize(rows, audit, out, checkpoint, strength)
    print(result["methods"], flush=True)


if __name__ == "__main__":
    main()
