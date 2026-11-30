"""复用历史 mix 综合误差，并测量起步或到达时刻。"""
import numpy as np
from scipy.spatial.transform import Rotation

from methods import progress


INVALID_COST = 6.0


def event_time(poses, phase):
    """起步/到达的代理时刻：第一次走过总路程 5% / 95%。"""
    arc = progress(poses)
    if arc is None:
        return None
    threshold = {"start_rest": 0.05, "end_rest": 0.95}[phase]
    after = np.searchsorted(arc, threshold, side="left")
    before = after - 1
    fraction = (threshold - arc[before]) / (arc[after] - arc[before])
    return float((before + fraction) / (len(poses) - 1))


def score(poses, reference, phase):
    if poses is None or not np.isfinite(poses).all():
        return {"cost": INVALID_COST, "event_error": None, "signed_event_error": None,
                "position_ade": None, "rotation_deg": None}
    pred = np.asarray(poses, dtype=np.float64)
    pred = np.linalg.solve(pred[0], pred)
    truth = np.asarray(reference, dtype=np.float64)
    truth = np.linalg.solve(truth[0], truth)
    # 按归档评测协议，只对真值平移按最大离原点距离做这一步缩放。
    truth[:, :3, 3] /= np.linalg.norm(truth[:, :3, 3], axis=1).max() + 1e-5
    position = float(np.linalg.norm(pred[:, :3, 3] - truth[:, :3, 3], axis=1).mean())
    relative = truth[:, :3, :3].transpose(0, 2, 1) @ pred[:, :3, :3]
    angle = float(np.rad2deg(Rotation.from_matrix(relative).magnitude()).mean())
    predicted_time, true_time = event_time(pred, phase), event_time(truth, phase)
    delta = (None if predicted_time is None or true_time is None
             else predicted_time - true_time)
    return {"cost": position + angle / 180, "event_error": None if delta is None else abs(delta),
            "signed_event_error": delta, "position_ade": position, "rotation_deg": angle}
