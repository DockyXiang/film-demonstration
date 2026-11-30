"""三组共享一条 mix 路径，仅改变沿路径前进的时间。"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def progress(poses):
    """每帧累计平移路程占比；纯旋转或静止时没有平移进度。"""
    xyz = poses[:, :3, 3]
    arc = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
    return arc / arc[-1] if arc[-1] > 1e-8 else None


def select_demo(case):
    """候选已按描述相似度排序，取首个同顺序且有平移进度的示范。"""
    return next((d for d in case["candidates"]
                 if d["phase"] == case["phase"] and d["progress"] is not None), None)


def retime(poses, target):
    source = progress(poses)
    if source is None or np.allclose(source, target, rtol=0, atol=1e-10):
        return poses.copy()

    # 找到每个目标进度对应的原轨迹小段。中途平移不变的重复点取其末帧。
    right = np.searchsorted(source, target, side="right").clip(1, len(source) - 1)
    left = right - 1
    span = source[right] - source[left]
    frac = np.divide(target - source[left], span, out=np.zeros_like(target), where=span > 0)
    frame = left + frac
    frame[target <= 0] = 0
    frame[target >= 1] = len(source) - 1

    ticks = np.arange(len(poses))
    out = poses.copy()
    for axis in range(3):
        out[:, axis, 3] = np.interp(frame, ticks, poses[:, axis, 3])
    out[:, :3, :3] = Slerp(ticks, Rotation.from_matrix(poses[:, :3, :3]))(frame).as_matrix()
    out[0], out[-1] = poses[0], poses[-1]
    return out


def variants(poses, case):
    time = np.linspace(0, 1, len(poses))
    # 固定停留四分之一镜头，其余时间沿平移路径匀速走完。
    if case["phase"] == "start_rest":
        rule = np.clip((time - 0.25) / 0.75, 0, 1)
    elif case["phase"] == "end_rest":
        rule = np.clip(time / 0.75, 0, 1)
    else:
        raise ValueError(f"未知动作顺序 {case['phase']!r}")
    demo = select_demo(case)
    if demo is None:
        transferred = poses
    else:
        curve = np.asarray(demo["progress"], dtype=float)
        target = np.interp(time, np.linspace(0, 1, len(curve)), curve)
        transferred = retime(poses, target)
    return {"mix": poses, "rule": retime(poses, rule), "demo": transferred}
