"""Train deployment-only visual/token adapters from frozen GenDoP features."""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261123
POS = torch.arange(300)
SPLIT_SIZES = {"A": 800, "B": 200}
# These are fixed in advance. The released checkpoint always uses the last epoch.
BATCH, EPOCHS, META_EVERY, TOPK = 4, 10, 5, 8
AUX_WEIGHT, ADAPTER_LR, SELECTOR_LR = 0.15, 0.025, 0.001
MOMENTUM, WEIGHT_DECAY = 0.9, 0.0001


class Adapter(nn.Module):
    """Adds scores only to coordinate tokens 3..259. No retrieval at deployment."""

    def __init__(self, width=128):
        super().__init__()
        self.hidden = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        self.image = nn.Linear(512, width)
        self.slot = nn.Embedding(10, width)
        self.phase = nn.Embedding(3, width)
        self.fuse = nn.Sequential(nn.LayerNorm(width), nn.GELU())
        self.hint = nn.Linear(width, 6)
        self.correction = nn.Sequential(nn.Linear(width + 6, width), nn.GELU(), nn.Linear(width, 257))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def token_features(self, h, visual, token_positions):
        positions = token_positions.long().to(h.device)
        phase = torch.div(positions.clamp_min(0), 100, rounding_mode="floor").clamp_max(2)
        image = F.normalize(visual.float(), dim=-1) * math.sqrt(512)
        return self.fuse(self.hidden(h.float()) + self.image(image)[:, None]
                         + self.slot(positions.remainder(10)) + self.phase(phase))

    def predict(self, h, visual, token_positions):
        features = self.token_features(h, visual, token_positions)
        local_motion = self.hint(features)
        delta = self.correction(torch.cat([features, local_motion], dim=-1))
        return F.pad(delta, (3, 0)), local_motion

    def forward(self, h, visual, token_positions):
        return self.predict(h, visual, token_positions)[0]


def load_adapter(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    adapter = Adapter(width=checkpoint["width"])
    adapter.load_state_dict(checkpoint["state_dict"], strict=True)
    return adapter.eval()


class Selector(nn.Module):
    """Train-only scoring of the eight cross-source reference trajectories."""

    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512 * 2 + 18, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, query_text, query_image, ref_text, ref_image, ref_motion):
        text_agreement = query_text[:, None, :] * ref_text * 512
        image_agreement = query_image[:, None, :] * ref_image * 512
        descriptors = torch.cat([text_agreement, image_agreement, ref_motion.flatten(-2)], dim=-1)
        return self.net(descriptors).squeeze(-1).softmax(dim=-1)


class Bank:
    def __init__(self, rows, features_dir):
        self.rows = rows
        shapes = {"h": (300, 1024), "logits": (300, 260), "tokens": (300,),
                  "visual": (512,), "text": (512,), "motion": (3, 6)}
        dtypes = {"h": torch.float16, "logits": torch.float16, "tokens": torch.long,
                  "visual": torch.float32, "text": torch.float32, "motion": torch.float32}
        self.data = {key: torch.empty((len(rows), *shape), dtype=dtypes[key]) for key, shape in shapes.items()}
        for i, row in enumerate(rows):
            path = features_dir / (row["clip_id"] + ".npz")
            with np.load(path, allow_pickle=False) as feat:
                for key, shape in shapes.items():
                    value = feat[key]
                    if value.shape != shape or not np.isfinite(value).all():
                        raise ValueError(f"Invalid {key} shape or values in {path}")
                    self.data[key][i].copy_(torch.from_numpy(value))
        for key in ("visual", "text"):
            if torch.any(self.data[key].norm(dim=-1) < 1e-7):
                raise ValueError(f"Encountered empty {key} embeddings")
            self.data[key] = F.normalize(self.data[key], dim=-1)
        if self.data["tokens"].min() < 3 or self.data["tokens"].max() > 259:
            raise ValueError("Expected official coordinate token IDs 3..259 (without BOS/EOS)")

    def learner_batch(self, indices, device):
        return {k: self.data[k][indices].to(device) for k in ("h", "logits", "tokens", "visual")}


def cross_source_references(bank):
    text, image = bank.data["text"], bank.data["visual"]
    similarity = (text @ text.T + image @ image.T) / 2
    sources = np.array([row["source_id"] for row in bank.rows])
    same = torch.from_numpy(sources[:, None] == sources[None, :])
    if ((~same).sum(dim=1) < TOPK).any():
        raise ValueError("Too few cross-source demonstration candidates")
    similarity.masked_fill_(same, -torch.inf)
    # Stable tie-breaking follows the sorted clip IDs in the manifest.
    candidates = torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :TOPK]
    assert not same.gather(1, candidates).any()
    return candidates


def ce(base, delta, targets):
    return F.cross_entropy((base.float() + delta.float()).reshape(-1, 260), targets.reshape(-1))


def virtual_sgd(adapter, grads, optimizer):
    """The exact next ordinary SGD-with-momentum step, preserving the gradient to phi."""
    group = optimizer.param_groups[0]
    updates = {}
    for (name, param), grad in zip(adapter.named_parameters(), grads):
        direction = grad + group["weight_decay"] * param
        buffer = optimizer.state[param].get("momentum_buffer")
        if buffer is not None:
            direction = direction + group["momentum"] * buffer
        updates[name] = param - group["lr"] * direction
    return updates


def atomic_checkpoint(payload, path):
    temp = path.with_suffix(".part")
    torch.save(payload, temp)
    os.replace(temp, path)


def fit_one(mode, train, outer, refs, root, device, epochs=EPOCHS, seed=SEED):
    torch.manual_seed(seed)
    adapter = Adapter().to(device)
    student_opt = torch.optim.SGD(adapter.parameters(), lr=ADAPTER_LR, momentum=MOMENTUM,
                                  weight_decay=WEIGHT_DECAY, foreach=False)
    selector = Selector().to(device) if mode == "meta" else None
    selector_opt = torch.optim.AdamW(selector.parameters(), lr=SELECTOR_LR) if selector else None
    params = list(adapter.parameters())
    # Identical A minibatches and initial student weights in every arm.
    order_a = torch.Generator().manual_seed(seed + 1)
    order_b = torch.Generator().manual_seed(seed + 2)
    outer_batches = []
    student_positions = POS.to(device)
    phases = (student_positions // 100).clamp_max(2)
    hints = train.data["motion"]
    feat_mean = hints.mean(dim=0, keepdim=True)
    feat_std = hints.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    # Training data alone sets the normalization. A near-constant feature stays near zero.
    train_motion = ((hints - feat_mean) / feat_std).to(device)
    ref_ids = refs.to(device)
    text, image = (train.data[k].to(device) for k in ("text", "visual"))
    cumulative, hypernorms, epoch_rows = 0, [], []
    start = time.perf_counter()
    for epoch in range(epochs):
        adapter.train()
        means = {"ce": [], "aux": [], "outer_ce": [], "selector_entropy": [], "hyper_norm": []}
        for ids in torch.randperm(len(train.rows), generator=order_a).split(BATCH):
            cumulative += 1
            meta_update = mode == "meta" and cumulative % META_EVERY == 0
            batch = train.learner_batch(ids, device)
            d, pred_motion = adapter.predict(batch["h"], batch["visual"], student_positions)
            base_loss = ce(batch["logits"], d, batch["tokens"])
            means["ce"].append(base_loss.detach())
            loss = base_loss
            if mode != "plain":
                ix = ids.to(device)
                j = ref_ids[ix]
                if mode == "meta":
                    with torch.set_grad_enabled(meta_update):
                        weights = selector(text[ix], image[ix], text[j], image[j], train_motion[j])
                    entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1).mean()
                    means["selector_entropy"].append(entropy.detach())
                else:
                    weights = train_motion.new_full(j.shape, 1 / TOPK)
                target_hint = (weights[..., None, None] * train_motion[j]).sum(dim=1)
                aux = F.smooth_l1_loss(pred_motion, target_hint[:, phases, :])
                means["aux"].append(aux.detach())
                loss = loss + AUX_WEIGHT * aux

            student_opt.zero_grad(set_to_none=True)
            if meta_update:
                if not outer_batches:
                    perm = torch.randperm(len(outer.rows), generator=order_b)
                    outer_batches = list(reversed(perm.split(BATCH)))
                b = outer.learner_batch(outer_batches.pop(), device)
                a_grads = torch.autograd.grad(loss, params, create_graph=True)
                fast = virtual_sgd(adapter, a_grads, student_opt)
                # Only query-image features + GenDoP states in B. No demonstrator enters B's forward.
                delta_b = functional_call(adapter, fast, (b["h"], b["visual"], student_positions))
                meta_loss = ce(b["logits"], delta_b, b["tokens"])
                phi_grads = torch.autograd.grad(meta_loss, tuple(selector.parameters()))
                hypernorm = torch.stack([g.detach().square().sum() for g in phi_grads]).sum().sqrt()
                means["hyper_norm"].append(hypernorm)
                hypernorms.append(hypernorm)
                means["outer_ce"].append(meta_loss.detach())
                selector_opt.zero_grad(set_to_none=True)
                for p, g in zip(selector.parameters(), phi_grads):
                    p.grad = g.detach()
                selector_opt.step()
                for p, g in zip(params, a_grads):
                    p.grad = g.detach()
            else:
                loss.backward()
            student_opt.step()

        row = {"epoch": epoch + 1, "step": cumulative}
        row.update({k: torch.stack(v).mean().item() for k, v in means.items() if v})
        if not all(math.isfinite(x) for x in row.values()):
            raise ValueError(f"{mode} nonfinite training statistic: {row}")
        epoch_rows.append(row)
        print(mode, json.dumps(row, ensure_ascii=True), flush=True)

    stats = {"variant": mode, "seed": seed, "epochs": epochs, "batch": BATCH, "steps": cumulative,
             "meta_every": META_EVERY, "topk": TOPK, "aux_weight": AUX_WEIGHT if mode != "plain" else 0,
             "adapter_lr": ADAPTER_LR, "adapter_momentum": MOMENTUM, "adapter_wd": WEIGHT_DECAY,
             "selector_lr": SELECTOR_LR if selector else None,
             "train_count": len(train.rows), "outer_count": len(outer.rows),
             "adapter_parameters": sum(x.numel() for x in params),
             "selector_parameters": sum(x.numel() for x in selector.parameters()) if selector else 0,
             "outer_updates": len(hypernorms), "train_seconds": time.perf_counter() - start,
             "epochs_history": epoch_rows}
    if hypernorms:
        norms = torch.stack(hypernorms).cpu()
        if not norms.isfinite().all() or not (norms > 0).any():
            raise ValueError("The train-to-outer selector hypergradient is absent or non-finite.")
        stats.update(hypergrad_nonzero=int((norms > 0).sum()), hypergrad_min=norms.min().item(),
                     hypergrad_median=norms.median().item(), hypergrad_max=norms.max().item())
    model_dir, log_dir = root / "models", root / "train_logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    atomic_checkpoint({"state_dict": adapter.cpu().state_dict(), "width": 128, "variant": mode,
                       "seed": seed, "epochs": epochs}, model_dir / f"{mode}.pt")
    if selector is not None:
        atomic_checkpoint({"state_dict": selector.cpu().state_dict(), "mean": feat_mean,
                           "std": feat_std}, model_dir / "selector_training_only.pt")
    (log_dir / f"{mode}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def train_run(root, device):
    with (root / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as fp:
        rows = [r for r in csv.DictReader(fp) if r["split"] in SPLIT_SIZES]
    groups = {s: sorted((r for r in rows if r["split"] == s), key=lambda x: x["clip_id"])
              for s in SPLIT_SIZES}
    if {s: len(g) for s, g in groups.items()} != SPLIT_SIZES:
        raise ValueError(f"Expected A/B counts {SPLIT_SIZES}")
    if len(set(r["clip_id"] for r in rows)) != len(rows) or any(not r["source_id"] for r in rows):
        raise ValueError("Invalid training clip/source IDs")
    if {r["source_id"] for r in groups["A"]} & {r["source_id"] for r in groups["B"]}:
        raise ValueError("A and B contain overlapping source IDs")
    train, outer = (Bank(groups[s], root / "features") for s in ("A", "B"))
    refs = cross_source_references(train)
    log_dir = root / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "train_references.csv").open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["query"] + [f"rank_{k + 1}" for k in range(TOPK)])
        for r, indices in zip(train.rows, refs.tolist()):
            w.writerow([r["clip_id"], *[train.rows[j]["clip_id"] for j in indices]])
    for mode in ("plain", "uniform", "meta"):
        fit_one(mode, train, outer, refs, root, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train_run(args.root.resolve(), torch.device(args.device))
