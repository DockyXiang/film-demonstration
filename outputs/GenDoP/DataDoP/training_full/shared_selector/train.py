"""Train a generator-independent selector on A, then score fixed A demonstrations for B."""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
FULL = ROOT.parent
sys.path.insert(0, str(FULL / "paired_win"))
from pair_data import partition

CONFIG = dict(seed=20261127, epochs=25, batch=256, learning_rate=0.001, weight_decay=0.0001,
              temperature=0.2, text_size=512, hist_size=19, width=64, match_width=48)


class DemoSelector(nn.Module):
    """Return one score per demonstration. No query trajectory or generator state is an input."""

    def __init__(self, config):
        super().__init__()
        text, motion = config["text_size"], config["hist_size"]
        width, hidden = config["width"], config["match_width"]
        self.text_scale = math.sqrt(text)
        self.temperature = config["temperature"]
        self.text = nn.Sequential(nn.Linear(text, width), nn.GELU())
        self.motion = nn.Linear(width, motion)
        self.match = nn.Sequential(nn.Linear(width + 2 * motion + 1, hidden), nn.GELU(),
                                   nn.Linear(hidden, 1))
        nn.init.zeros_(self.match[-1].weight)
        nn.init.zeros_(self.match[-1].bias)

    def forward(self, query_text, demo_hist, text_cosine):
        embedding = self.text(query_text * self.text_scale)
        estimated = self.motion(embedding).softmax(dim=-1)
        difference = (estimated[:, None] - demo_hist).abs()
        content = embedding[:, None].expand(-1, demo_hist.shape[1], -1)
        features = torch.cat((content, demo_hist, difference, text_cosine.unsqueeze(-1)), dim=-1)
        return -0.5 * difference.sum(dim=-1) / self.temperature + self.match(features).squeeze(-1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_save(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def check_indices(indices, candidates, rows, bank):
    wanted = np.array([int(row["global_index"]) for row in rows], dtype=np.int64)
    sources = np.array([row["source_id"] for row in bank])
    query_sources = np.array([row["source_id"] for row in rows])
    if not np.array_equal(indices, wanted) or candidates.shape != (len(rows), 32):
        raise ValueError("Cohort order or candidate dimensions differ from the registered split")
    if np.any(candidates < 0) or np.any(candidates >= len(bank)):
        raise ValueError("Candidate index outside A")
    if np.any(np.diff(np.sort(candidates, axis=1), axis=1) == 0):
        raise ValueError("Duplicate demonstration in candidate list")
    if np.any(sources[candidates] == query_sources[:, None]):
        raise ValueError("A demonstration shares its query's source")


@torch.no_grad()
def text_agreement(queries, bank, candidates):
    matches = torch.empty(candidates.shape, device=queries.device)
    for start in range(0, len(queries), CONFIG["batch"]):
        sl = slice(start, start + CONFIG["batch"])
        matches[sl] = (queries[sl, None] * bank[candidates[sl]]).sum(dim=-1)
    return matches


def run(device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CONFIG["seed"])
    prepared = ROOT / "prepared.npz"
    text_path = FULL.parent / "ranking/text_unit.npy"
    spec = dict(config=CONFIG, prepared_sha256=digest(prepared), text_sha256=digest(text_path),
                code_sha256=digest(Path(__file__)), device=str(device), selection="fixed epochs; train on A only")
    weights_path = ROOT / "selector.pt"
    scores_path = ROOT / "scores.npz"
    report_path = ROOT / "training.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report["protocol"] != spec or report["selector_sha256"] != digest(weights_path)
                or report["scores_sha256"] != digest(scores_path)):
            raise RuntimeError("Published selector files do not match the active training protocol")
        return

    bank_rows, feedback_rows, _ = partition()
    with np.load(prepared, allow_pickle=False) as f:
        train_ids = f["train_indices"].astype(np.int64)
        refs = f["train_candidates"].astype(np.int64)
        hist = f["train_hist"].astype(np.float32)
    check_indices(train_ids, refs, bank_rows, bank_rows)
    if (hist.shape != (len(bank_rows), CONFIG["hist_size"]) or not np.isfinite(hist).all()
            or hist.min() < 0 or not np.allclose(hist.sum(axis=1), 1, atol=2e-6)):
        raise ValueError("Invalid A motion signatures")
    vectors = np.load(text_path, mmap_mode="r", allow_pickle=False)
    text = torch.from_numpy(vectors[train_ids].astype(np.float32)).to(device)
    hist = torch.from_numpy(hist).to(device)
    refs = torch.from_numpy(refs).to(device)
    cos = text_agreement(text, text, refs)
    target = torch.softmax(-0.5 * (hist[:, None] - hist[refs]).abs().sum(dim=-1) / CONFIG["temperature"], dim=-1)
    selector = DemoSelector(CONFIG).to(device)
    opt = torch.optim.AdamW(selector.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    history = []
    start = time.perf_counter()
    for epoch in range(CONFIG["epochs"]):
        rng = torch.Generator().manual_seed(CONFIG["seed"] + epoch)
        order = torch.randperm(len(train_ids), generator=rng).to(device)
        ce_sum = torch.zeros((), device=device)
        for ids in order.split(CONFIG["batch"]):
            logits = selector(text[ids], hist[refs[ids]], cos[ids])
            ce = -(target[ids] * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            ce.backward()
            opt.step()
            ce_sum += ce.detach() * len(ids)
        value = float(ce_sum / len(train_ids))
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}")
        history.append(value)
        print(f"Epoch {epoch+1:02d}/{CONFIG['epochs']} A soft-label CE {value:.6f}", flush=True)

    selector.eval()
    checkpoint = dict(state_dict={k:v.detach().cpu() for k,v in selector.state_dict().items()},
                      config=CONFIG, protocol=spec, inputs=["query CLIP text unit vector",
                          "candidate signed motion histogram", "query-candidate text cosine"])
    atomic_save(weights_path, lambda f: torch.save(checkpoint, f))

    with np.load(prepared, allow_pickle=False) as f:
        feedback_ids = f["feedback_indices"].astype(np.int64)
        feedback_refs = f["feedback_candidates"].astype(np.int64)
    check_indices(feedback_ids, feedback_refs, feedback_rows, bank_rows)
    with torch.inference_mode():
        query = torch.from_numpy(vectors[feedback_ids].astype(np.float32)).to(device)
        selected = torch.from_numpy(feedback_refs).to(device)
        cosine = text_agreement(query, text, selected)
        predicted = []
        for sl_start in range(0, len(query), CONFIG["batch"]):
            sl = slice(sl_start, sl_start + CONFIG["batch"])
            logits = selector(query[sl], hist[selected[sl]], cosine[sl])
            predicted.append(logits.softmax(dim=-1).cpu().numpy())
    weights = np.concatenate(predicted, axis=0)
    if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid B predicted probabilities")
    model_sha = digest(weights_path)
    atomic_save(scores_path, lambda f: np.savez(f, weights=weights, feedback_indices=feedback_ids,
                feedback_candidates=feedback_refs, prepared_sha256=spec["prepared_sha256"], selector_sha256=model_sha))
    summary = dict(protocol=spec, selector_sha256=model_sha, scores_sha256=digest(scores_path),
                   train_queries=len(train_ids), feedback_queries=len(feedback_ids), candidates=32,
                   parameters=sum(p.numel() for p in selector.parameters()), epochs=CONFIG["epochs"],
                   updates=CONFIG["epochs"] * math.ceil(len(train_ids)/CONFIG["batch"]), train_ce=history,
                   seconds=time.perf_counter()-start)
    atomic_save(report_path, lambda f: f.write(json.dumps(summary, indent=2, allow_nan=False).encode("utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(torch.device(parser.parse_args().device))
