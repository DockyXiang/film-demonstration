"""CPU regression checks for the movie-reference cost and sampled-policy gradient."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from geometry_objective import INVALID_COST, PILOT, score_function_loss, trajectory_cost


def compare_saved_metrics():
    folder = PILOT / "aligned/historical_eval"
    with (folder / "per_clip.csv").open(encoding="utf-8-sig", newline="") as fh:
        # Fixed pre-existing outputs are used only to check units and coordinate
        # conventions; their values are never read by the training entry point.
        rows = [row for row in csv.DictReader(fh) if row["method"] == "meta"]
    errors, invalid = [], 0
    for row in rows:
        key = row["clip_id"]
        with np.load(folder / "rollouts/meta" / (key + ".npz")) as sample:
            ids = sample["native_ids"]
        with np.load(PILOT / "aligned/features" / (key + ".npz")) as feature:
            value, ade, angle, valid = trajectory_cost(ids, feature["c2w"])
        assert valid == (row["status"] == "valid")
        if valid:
            errors.append([abs(ade - float(row["position_ade"])),
                           abs(angle - float(row["rotation_deg"]))])
            assert np.isclose(value, ade + angle / 180)
        else:
            assert value == INVALID_COST and np.isnan(ade) and np.isnan(angle)
            invalid += 1
    max_ade, max_angle = np.max(errors, axis=0)
    assert max_ade < 1e-6 and max_angle < 1e-5
    return dict(n=len(rows), invalid=invalid, max_ADE_diff=max_ade, max_angle_deg_diff=max_angle)


def check_policy_gradient():
    # chosen-low-cost and chosen-high-cost actions share one scalar parameter.
    # Minimization should move probability towards the action with lower cost.
    scores = torch.zeros(2, 2, 260)
    active = torch.tensor([[True, False], [True, False]])
    ids = torch.tensor([[12, -1], [13, -1]])
    old = torch.full((2, 2), -np.log(2), dtype=torch.float32)
    support = np.zeros((2, 2, 260), dtype=np.bool_)
    support[:, 0, 12:14] = True
    support = torch.from_numpy(np.packbits(support, axis=-1, bitorder="little"))
    costs = torch.tensor([-1., 1.], requires_grad=True)
    residual = torch.zeros(1, 2, 260, requires_grad=True)
    loss = score_function_loss(scores, residual.expand(2, -1, -1), ids, old, support, active, costs)
    loss.backward()
    assert residual.grad[0, 0, 12+3] < 0 and residual.grad[0, 0, 13+3] > 0
    assert costs.grad is None and torch.count_nonzero(residual.grad) == 2
    # Cost of the action under the one-step model, differentiated independently.
    theta = torch.zeros(2, requires_grad=True)
    exact = (theta.softmax(0) * costs.detach()).sum() / 300
    exact.backward()
    torch.testing.assert_close(residual.grad[0, 0, 15:17], theta.grad, rtol=1e-6, atol=1e-8)
    return dict(exact_gradient=theta.grad.tolist(), sample_gradient=residual.grad[0, 0, 15:17].tolist())


if __name__ == "__main__":
    result = dict(archived_score_reproduction=compare_saved_metrics(), actor=check_policy_gradient())
    out = PILOT / "closedloop/checks"
    out.mkdir(parents=True, exist_ok=True)
    (out / "objective.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
