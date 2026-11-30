"""Build an offline viewer for every test shot using the release-time decoder."""

import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))
from make_viewer import PAGE, align_and_pack  # noqa: E402


def canonical(poses, reference=False):
    aligned = np.linalg.solve(poses[0], poses)
    if reference:
        aligned[:, :3, 3] /= np.linalg.norm(aligned[:, :3, 3], axis=1).max() + 1e-5
    return aligned


def distance(gt, pred):
    position = np.linalg.norm(gt[:, :3, 3] - pred[:, :3, 3], axis=1)
    relative_rot = gt[:, :3, :3].transpose(0, 2, 1) @ pred[:, :3, :3]
    angle = np.rad2deg(Rotation.from_matrix(relative_rot).magnitude())
    return position, angle


DIRECTORY = ROOT / "aligned" / "historical_eval"
ARMS = ("baseline", "meta")
REASONS = {
    "early_eos_or_wrong_length": "生成提前结束或长度异常",
    "invalid_native_id": "出现不支持的 Token",
    "zero_quaternion": "四元数长度为零",
    "nonpositive_focal": "焦距无效",
}


def clip_record(clip):
    shot = ROOT / "data" / "shots" / clip
    with (shot / "poses.json").open(encoding="utf-8-sig") as f:
        frames = json.load(f)["frames"]
    ground = np.asarray([r["transform_matrix"] for r in frames[:120:4]], dtype=float)
    reference = canonical(ground, reference=True)
    series = {"truth": {"poses": align_and_pack(ground, True)}}
    seeds = set()
    for arm in ARMS:
        with np.load(DIRECTORY / "rollouts" / arm / f"{clip}.npz") as rollout:
            assert str(rollout["protocol"]) == "july"
            seeds.add(int(rollout["seed"]))
            status = str(rollout["status"])
            values = {"status": status}
            if status == "valid":
                poses = rollout["normalized_c2w"].astype(float)
                p, r = distance(reference, canonical(poses))
                values.update(
                    poses=align_and_pack(poses, False),
                    ade=float(p.mean()), angle=float(r.mean()),
                    position=p.round(5).tolist(), rotation=r.round(4).tolist(),
                )
            else:
                values["reason"] = REASONS.get(status, status)
            series[arm] = values
    assert len(seeds) == 1, f"Unpaired seeds for {clip}"
    with (shot / "caption.json").open(encoding="utf-8-sig") as f:
        caption = json.load(f)["Movement"]
    return {"clip": clip, "caption": caption, "series": series}


def make_page(records):
    statuses = {arm: Counter(r["series"][arm]["status"] for r in records) for arm in ARMS}
    coverage = (
        f"七月发布版采样与解码 · 全部 {len(records)} 个测试镜头按编号排列。"
        f"原始 GenDoP 有效 {statuses['baseline']['valid']} 个，完整方案有效 {statuses['meta']['valid']} 个。"
    )
    note = (
        "拖动位姿滑块可逐步比较位置和朝向。所有轨迹均按首帧对齐。"
        "参考轨迹按每个镜头的最大位移归一化，近静止镜头的微小位置波动也会被放大。"
        "朝向差是两个相机旋转之间的夹角。"
        "生成提前结束时按无效记录，发布脚本的静止回退不计作生成轨迹。"
    )
    # Reuse the pilot's offline canvas, playback, orbit controls and pose packing.
    # Each edit must match once to avoid silently shipping an incompatible page.
    edits = (
        ('<title>DataDoP · 脱库生成轨迹对比</title>', '<title>DataDoP · 七月发布协议 3D 轨迹对比</title>'),
        ('<h1>脱库生成轨迹对比</h1>', f'<h1>修正 Token 编号后的 3D 轨迹对比</h1><p>{html.escape(coverage)}</p>'),
        ('const ids=["truth","baseline","meta","plain","uniform"];', 'const ids=["truth","baseline","meta"];'),
        ('meta:"示范反馈适配器"', 'meta:"完整方案（脱库）"'),
        ('<th>平均位置误差</th><th>平均朝向误差</th>', '<th>全程平均位置误差</th><th>全程平均朝向误差</th><th>当前位姿位置误差</th><th>当前位姿朝向误差</th>'),
        ('各轨迹对齐首帧，位置按评测使用的归一化单位表示。线框表示相机视野方向。误差在 30 个位姿上取平均。', note),
        (':"生成无效";', ':("无效 · "+s.reason);'),
        ('row.insertCell().id="angle-"+id;', 'row.insertCell().id="angle-"+id;row.insertCell().id="p-"+id;row.insertCell().id="r-"+id;'),
        ('$("frameLabel").textContent=(k+1)+" / 30";',
         '''$("frameLabel").textContent=(k+1)+" / 30";
   for (const id of ids) {
     const series = records[index].series[id];
     $("p-"+id).textContent=series.position?series.position[k].toFixed(3):"—";
     $("r-"+id).textContent=series.rotation?series.rotation[k].toFixed(1)+"°":"—";
   }'''),
    )
    page = PAGE
    for before, after in edits:
        if page.count(before) != 1:
            raise ValueError(f"Unexpected viewer template around {before[:55]}")
        page = page.replace(before, after)
    encoded = json.dumps(records, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return page.replace("__TRAJECTORIES__", encoded.replace("<", "\\u003c"))


def main():
    with (ROOT / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        clips = sorted(r["clip_id"] for r in csv.DictReader(f) if r["split"] == "T")
    assert len(clips) == len(set(clips)) == 200
    records = [clip_record(key) for key in clips]
    dest = DIRECTORY / "轨迹对比.html"
    temp = dest.with_suffix(".tmp")
    temp.write_text(make_page(records), encoding="utf-8")
    temp.replace(dest)
    print(f"{len(records)} clips, {dest.stat().st_size:,} bytes: {dest}")


if __name__ == "__main__":
    main()
