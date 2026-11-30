"""Compare training-shot motion with the auxiliary targets produced by each weighting rule."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
PILOT = OUT.parents[1]
sys.path.insert(0, str(PILOT / "scripts"))
from train_adapters import Selector


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    candidates = PILOT / "aligned/train_logs/train_references.csv"
    with candidates.open(encoding="utf-8-sig", newline="") as f:
        references = list(csv.reader(f))[1:]
    keys = [r[0] for r in references]
    index = {k: i for i, k in enumerate(keys)}
    neighbors = torch.tensor([[index[k] for k in r[1:]] for r in references])
    assert neighbors.shape == (800, 8) and (neighbors != torch.arange(800)[:, None]).all()
    fields = {k: [] for k in ("motion", "visual", "text")}
    for key in keys:
        with np.load(PILOT / "aligned/features" / (key + ".npz")) as feat:
            for k, values in fields.items():
                values.append(torch.from_numpy(feat[k]).float())
    motion = torch.stack(fields["motion"])
    text, visual = (F.normalize(torch.stack(fields[k])) for k in ("text", "visual"))
    mean, std = motion.mean(0, keepdim=True), motion.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    norm_motion = (motion - mean) / std
    refs = norm_motion[neighbors]
    uniform = refs.mean(1)
    weights_path = PILOT / "closedloop/models/selector_training_only.pt"
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(state["mean"], mean)
    torch.testing.assert_close(state["std"], std)
    selector = Selector().eval()
    selector.load_state_dict(state["state_dict"])
    w = selector(text, visual, text[neighbors], visual[neighbors], refs)
    weighted = (w[..., None, None] * refs).sum(1)
    err_even, err_learned = [F.smooth_l1_loss(y, norm_motion, reduction="none").mean((1,2)) for y in (uniform, weighted)]
    assert all(x.shape == (800,) and torch.isfinite(x).all() for x in (err_even, err_learned))
    result = dict(queries=len(keys), candidate_manifest_sha256=hashlib.sha256(candidates.read_bytes()).hexdigest(),
                  selector_sha256=hashlib.sha256(weights_path.read_bytes()).hexdigest(),
                  diagnostic="In-sample comparison of the auxiliary targets with each query's own standardized 3 x 6 pose descriptor. No adapter predictions or held-out evaluations enter this comparison.",
                  uniform_smooth_l1=err_even.mean().item(), selector_smooth_l1=err_learned.mean().item(),
                  selector_closer=int((err_learned < err_even).sum()), ties=int((err_even == err_learned).sum()))
    (OUT / "demo_targets.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
