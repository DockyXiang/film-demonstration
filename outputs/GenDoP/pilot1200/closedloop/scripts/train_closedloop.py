"""Two rounds of sampled-prefix adapter training with full-trajectory outer feedback."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT.parent
ALIGNED = PILOT / "aligned"
sys.path.insert(0, str(PILOT / "scripts"))
from train_adapters import Bank, Selector, SEED, load_adapter, atomic_checkpoint, virtual_sgd, ce
from geometry_objective import trajectory_cost, score_function_loss

SPLIT_SHA = "08376a40462ca8a14add7f1a2a1d1f2db591054c95448cbc0c28d08cdfa76142"
REFS_SHA = "71db19c4f270a1fc2e10160ff9a248c9f7f53f95d4cc64eb4efe1ac737a67042"
ROUND_BATCH = 4
ACTOR_WEIGHT, TEACHER_WEIGHT, HINT_WEIGHT = 12.0, 0.15, 0.15
LR, SELECTOR_LR = 0.015, 0.001


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_groups():
    path = PILOT / "data/manifest.csv"
    assert file_hash(path) == SPLIT_SHA
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = {s: sorted((r for r in rows if r["split"] == s), key=lambda r:r["clip_id"]) for s in ("A","B")}
    assert [len(groups[s]) for s in ("A","B")] == [800,200]
    assert len({r["source_id"] for group in groups.values() for r in group}) == 1000
    return groups


def reference_ids(rows):
    path = ALIGNED / "train_logs/train_references.csv"
    assert file_hash(path) == REFS_SHA
    index = {row["clip_id"]:i for i,row in enumerate(rows)}
    with path.open(encoding="utf-8-sig", newline="") as f:
        header, *references = csv.reader(f)
    assert len(header) == 9 and [r[0] for r in references] == list(index)
    indices = [[index[key] for key in row[1:]] for row in references]
    assert all(rows[i]["source_id"] != rows[j]["source_id"] for i,refs in enumerate(indices) for j in refs)
    return torch.tensor(indices, device="cuda")


class SampledBank:
    def __init__(self, rows, round_number, split, checkpoint_hash):
        folder = ROOT / f"round{round_number}" / split
        manifest = json.loads((folder / "summary.json").read_text())
        assert manifest["count"] == len(rows) and manifest["policy_sha256"] == checkpoint_hash
        self.paths = []
        measures = []
        for row in rows:
            key = row["clip_id"]
            path = folder / (key + ".npz")
            with np.load(path) as samples, np.load(ALIGNED / "features" / (key + ".npz")) as labels:
                assert str(samples["clip_id"]) == key and str(samples["checkpoint_sha256"]) == checkpoint_hash
                measures.append(trajectory_cost(samples["native_ids"][:int(samples["length"])], labels["c2w"]))
            self.paths.append(path)
        costs, pos, degrees, valid = np.array(measures).T
        assert np.isfinite(costs).all() and np.any(valid)
        # A baseline from other clips in the same split is independent of this sampled action.
        self.advantages = torch.as_tensor(costs - (costs.sum() - costs)/(len(costs)-1), dtype=torch.float32)
        self.stats = dict(clips=len(rows), valid=int(valid.sum()), mean_cost=float(costs.mean()),
                          mean_ade=float(np.nanmean(pos)), mean_angle_deg=float(np.nanmean(degrees)))

    def batch(self, indices):
        keys = ("h", "logits", "native_ids", "behavior_logp", "support_bits", "visual", "length")
        fields = {k:[] for k in keys}
        for idx in indices.tolist():
            with np.load(self.paths[idx]) as samples:
                for k in keys:
                    fields[k].append(samples[k])
        b = {k:torch.from_numpy(np.stack(v)).cuda() for k,v in fields.items()}
        b["mask"] = torch.arange(300, device="cuda")[None] < b["length"][:,None]
        b["adv"] = self.advantages[indices].cuda()
        return b


def actor(batch, delta):
    return score_function_loss(batch["logits"], delta, batch["native_ids"], batch["behavior_logp"],
                               batch["support_bits"], batch["mask"], batch["adv"])


def fit(round_number):
    torch.manual_seed(SEED + round_number)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    init = ALIGNED / "models" if round_number == 1 else ROOT / "round1/models"
    digest = file_hash(init / "meta.pt")
    groups = get_groups()
    refs = reference_ids(groups["A"])
    bank = Bank(groups["A"], ALIGNED / "features")
    sampled_a, sampled_b = [SampledBank(groups[s], round_number, s, digest) for s in ("A","B")]
    adapter = load_adapter(init / "meta.pt").train().cuda()
    selector = Selector().train().cuda()
    selection = torch.load(init / "selector_training_only.pt", map_location="cpu", weights_only=True)
    selector.load_state_dict(selection["state_dict"])
    learner = torch.optim.SGD(adapter.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4, foreach=False)
    selector_opt = torch.optim.AdamW(selector.parameters(), lr=SELECTOR_LR)
    if round_number > 1:
        state = torch.load(init / "optimizers.pt", map_location="cpu", weights_only=True)
        learner.load_state_dict(state["adapter"])
        selector_opt.load_state_dict(state["selector"])
    text, image = [bank.data[k].cuda() for k in ("text","visual")]
    motions = ((bank.data["motion"] - selection["mean"]) / selection["std"]).cuda()
    theta = tuple(adapter.parameters())
    pos = torch.arange(300, device="cuda")
    phase = pos // 100
    batches = [torch.randperm(len(groups[s]),generator=torch.Generator().manual_seed(SEED+100*round_number+i)).split(ROUND_BATCH)
               for i,s in enumerate(("A","B"))]
    outer = iter(batches[1])
    logs = []
    started = time.perf_counter()
    for step, ids in enumerate(batches[0], 1):
        meta_step = (step % 4 == 0)
        batch = sampled_a.batch(ids)
        labelled = bank.learner_batch(ids, "cuda")
        assert torch.allclose(F.normalize(batch["visual"], dim=-1), labelled["visual"], atol=3e-5)
        delta, hint = adapter.predict(batch["h"], batch["visual"], pos)
        policy = actor(batch, delta)
        teacher_ce = ce(labelled["logits"], adapter(labelled["h"], labelled["visual"], pos), labelled["tokens"])
        ix = ids.cuda()
        neighbors = refs[ix]
        with torch.set_grad_enabled(meta_step):
            weights = selector(text[ix], image[ix], text[neighbors], image[neighbors], motions[neighbors])
        targets = (weights[...,None,None] * motions[neighbors]).sum(1)[:,phase,:]
        hint_error = F.smooth_l1_loss(hint, targets, reduction="none").mean(dim=-1)
        hint_loss = (hint_error * batch["mask"]).sum() / batch["mask"].sum()
        loss = ACTOR_WEIGHT * policy + TEACHER_WEIGHT * teacher_ce + HINT_WEIGHT * hint_loss
        learner.zero_grad(set_to_none=True)
        record = dict(step=step, actor=float(policy.detach()), anchor_ce=float(teacher_ce.detach()),
                      auxiliary=float(hint_loss.detach()))
        if meta_step:
            grads = torch.autograd.grad(loss, theta, create_graph=True)
            fast = virtual_sgd(adapter, grads, learner)
            feedback = sampled_b.batch(next(outer))
            scores = functional_call(adapter, fast, (feedback["h"], feedback["visual"], pos))
            objective = actor(feedback, scores)
            selector_grads = torch.autograd.grad(objective, tuple(selector.parameters()))
            hypernorm = torch.stack([g.detach().square().sum() for g in selector_grads]).sum().sqrt()
            record.update(outer_actor=float(objective.detach()), selector_gradient=float(hypernorm))
            selector_opt.zero_grad(set_to_none=True)
            for p,g in zip(selector.parameters(),selector_grads):
                p.grad = g.detach()
            selector_opt.step()
            for p,g in zip(theta,grads):
                p.grad = g.detach()
        else:
            loss.backward()
        if not all(np.isfinite(list(record.values()))):
            raise FloatingPointError(record)
        learner.step()
        logs.append(record)
        if step % 50 == 0:
            print("round",round_number,"step",step,record,flush=True)
    assert next(outer, None) is None
    norms = [r["selector_gradient"] for r in logs if "selector_gradient" in r]
    assert len(norms) == 50 and min(norms) > 0
    assert all(torch.isfinite(p).all() for p in (*theta,*selector.parameters()))
    destination = ROOT / f"round{round_number}/models"
    destination.mkdir(exist_ok=True)
    adapter_checkpoint = dict(width=128, state_dict=adapter.cpu().state_dict(),
                              variant="self_prefix_trajectory_feedback", seed=SEED, round=round_number)
    selector_checkpoint = dict(state_dict=selector.cpu().state_dict(), mean=selection["mean"], std=selection["std"])
    atomic_checkpoint(adapter_checkpoint, destination / "meta.pt")
    atomic_checkpoint(selector_checkpoint, destination / "selector_training_only.pt")
    atomic_checkpoint(dict(adapter=learner.state_dict(),selector=selector_opt.state_dict()), destination / "optimizers.pt")
    if round_number == 2:
        import shutil
        (ROOT/"models").mkdir(exist_ok=True)
        for name in ("meta.pt","selector_training_only.pt"):
            shutil.copyfile(destination/name, ROOT/"models"/name)
    result = dict(round=round_number, behavior_sha256=digest, output_sha256=file_hash(destination/"meta.pt"),
                  split_sha256=SPLIT_SHA, candidates_sha256=REFS_SHA, adapter_updates=len(logs),
                  selector_updates=len(norms), nonzero_hypergradients=len(norms),
                  hypergradient_median=float(np.median(norms)), seconds=time.perf_counter()-started,
                  rollout={"A":sampled_a.stats,"B":sampled_b.stats}, updates=logs)
    (destination.parent/"training.json").write_text(json.dumps(result,indent=2,allow_nan=False), encoding="utf-8")
    print("complete",round_number,result["rollout"],"median hypergradient",result["hypergradient_median"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(1,2), required=True)
    fit(parser.parse_args().round)
