"""Source-disjoint DGCA split, training-only neighbors and bounded-memory supervised training."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
RANK = DATA / "ranking"
PILOT = DATA.parent / "pilot1200"
SPLIT = ROOT / "data"
CACHE = ROOT / "cache"
WARM = ROOT / "warmup"
sys.path.insert(0, str(PILOT / "scripts"))
import train_adapters as dgca

SEED, K = 20261123, 32
FIELDS = {"h": (np.float16, (300, 1024)), "logits": (np.float16, (300, 260)),
          "tokens": (np.int16, (300,))}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    os.replace(tmp, path)


def write_json(path, value):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_ids(rows, split):
    return np.array([int(r["index"]) for r in rows if r["split"] == split], dtype=np.int64)


def prepare():
    SPLIT.mkdir(exist_ok=True)
    rows = csv_rows(RANK / "clip_index.csv")
    keys = [r["clip_id"] for r in rows]
    assert len(set(keys)) == len(keys) == 28971 and keys == sorted(keys)
    assert all(int(r["index"]) == i for i, r in enumerate(rows))
    old = csv_rows(PILOT / "data/manifest.csv")
    old_sources = {r["source_id"]: r["split"] for r in old}
    assert len(old_sources) == len(old) == 1200
    sizes = Counter(r["source_id"] for r in rows)
    assignment = old_sources.copy()
    counts = Counter()
    for source, split in assignment.items():
        counts[split] += sizes[source]
    # Balance numbers of shots while retaining whole sources and the pilot's A/B/T membership.
    targets = dict(A=19314, B=4829, T=4828)
    free = sorted(sizes.keys() - assignment.keys(), key=lambda s: (-sizes[s], hashlib.sha256(f"{SEED}/{s}".encode()).digest()))
    for source in free:
        split = max(targets, key=lambda k: (targets[k] - counts[k]) / targets[k])
        assignment[source] = split
        counts[split] += sizes[source]
    for r in rows:
        r["split"] = assignment[r["source_id"]]
        r["global_index"] = int(r["index"])
    by_key = {r["clip_id"]: r for r in rows}
    assert all(by_key[r["clip_id"]]["split"] == r["split"] and by_key[r["clip_id"]]["source_id"] == r["source_id"] for r in old)
    manifest = SPLIT / "manifest.csv"
    write_csv(manifest, rows[0].keys(), (r.values() for r in rows))
    a_ids = split_ids(rows, "A")
    to_local = np.full(65536, -1, dtype=np.int32)
    to_local[a_ids] = np.arange(len(a_ids))
    raw = np.load(RANK / "retrieval_ids.npy", mmap_mode="r")
    refs = np.empty((len(a_ids), K), dtype=np.int32)
    sources = np.array([r["source_id"] for r in rows])
    for i, ix in enumerate(a_ids):
        limit = K * 4
        while True:
            within = to_local[raw[ix, :limit]]
            eligible = within[within >= 0]
            if len(eligible) >= K:
                refs[i] = eligible[:K]
                break
            if limit >= len(rows):
                raise ValueError(f"Too few eligible candidates for {keys[ix]}")
            limit *= 2
        assert len(np.unique(refs[i])) == K and (sources[a_ids[refs[i]]] != sources[ix]).all()
    refs_path = SPLIT / "train_references.npy"
    with refs_path.with_suffix(".part").open("wb") as f:
        np.save(f, refs)
    os.replace(refs_path.with_suffix(".part"), refs_path)
    a_keys = np.array(keys)[a_ids]
    write_csv(SPLIT / "train_references.csv", ["query", *(f"rank_{j+1}" for j in range(K))],
              ([a_keys[i], *a_keys[item]] for i, item in enumerate(refs)))
    audit = dict(seed=SEED, shots=dict(counts), sources=dict(Counter(assignment.values())),
                 old_pilot_memberships_preserved=len(old), no_cross_split_sources=True,
                 topk=K, source_disjoint_pairs=len(a_ids)*K, manifest_sha256=sha(manifest),
                 references_sha256=sha(refs_path), references_csv_sha256=sha(SPLIT / "train_references.csv"),
                 ranking_index_sha256=sha(RANK / "clip_index.csv"),
                 procedure="Assign remaining whole sources from largest to smallest by relative shot deficit; ties use the fixed seed. Retain CLIP retrieval order among cross-source A-only candidates.")
    write_json(SPLIT / "split_audit.json", audit)
    print(json.dumps(audit), flush=True)


def pack():
    rows = csv_rows(SPLIT / "manifest.csv")
    split_hash = sha(SPLIT / "manifest.csv")
    CACHE.mkdir(exist_ok=True)
    if (CACHE / "complete.json").exists():
        marker = read_json(CACHE / "complete.json")
        if marker["manifest_sha256"] != split_hash:
            raise ValueError("Training cache belongs to a different split")
        for split in ("A","B"):
            for name in FIELDS:
                if not (CACHE / split / (name+".npy")).is_file():
                    raise FileNotFoundError(f"Missing {split}/{name} cache")
        return
    start = time.perf_counter()
    for split in ("A", "B"):
        selected = [r for r in rows if r["split"] == split]
        folder = CACHE / split
        folder.mkdir(exist_ok=True)
        arrays = {name: np.lib.format.open_memmap(folder / (name + ".part.npy"), mode="w+", dtype=kind,
                                                   shape=(len(selected), *shape)) for name, (kind, shape) in FIELDS.items()}
        for i, r in enumerate(selected):
            with np.load(DATA / "features" / (r["clip_id"] + ".npz"), allow_pickle=False) as feat:
                for key in FIELDS:
                    arrays[key][i] = feat[key]
            if i and i % 3000 == 0:
                print("cache", split, i, "/", len(selected), flush=True)
        for arr in arrays.values():
            arr.flush()
        del arr, arrays
        for name in FIELDS:
            os.replace(folder / (name + ".part.npy"), folder / (name + ".npy"))
    write_json(CACHE / "complete.json", dict(manifest_sha256=split_hash, seconds=time.perf_counter()-start,
               splits={s:len(split_ids(rows,s)) for s in ("A","B")}))
    print("cache ready", flush=True)


class PrefixCache:
    def __init__(self, split, ids):
        self.rows = ids
        self.large = {name: np.load(CACHE / split / (name + ".npy"), mmap_mode="r") for name in FIELDS}
        self.visual = np.load(RANK / "image_unit.npy", mmap_mode="r")[ids]
        for name, data in self.large.items():
            assert data.shape == (len(ids), *FIELDS[name][1])

    def batch(self, local_ids):
        ix = local_ids.numpy()
        h, logits, tokens = (torch.from_numpy(self.large[n][ix]).cuda() for n in ("h", "logits", "tokens"))
        return h, logits, tokens.long(), torch.from_numpy(self.visual[ix]).cuda()


def fit(arm, smoke_steps=0, *, feedback_global_ids=None, output_dir=None, demo_targets=None):
    """Identical A training for the three arms; only demo supervision and B reweighting differ."""
    if arm not in ("plain", "uniform", "selector"):
        raise ValueError(arm)
    target_signature = demo_targets.signature if demo_targets is not None else None
    if demo_targets is not None and (arm != "selector" or output_dir is None):
        raise ValueError("Customized demonstration targets require a separate selector run")
    cache_info = read_json(CACHE / "complete.json")
    audit = read_json(SPLIT / "split_audit.json")
    manifest_hash = sha(SPLIT / "manifest.csv")
    refs_hash = sha(SPLIT / "train_references.npy")
    assert cache_info["manifest_sha256"] == audit["manifest_sha256"] == manifest_hash
    assert refs_hash == audit["references_sha256"]
    rows = csv_rows(SPLIT / "manifest.csv")
    a_rows, b_rows = (split_ids(rows, k) for k in ("A", "B"))
    learner = PrefixCache("A", a_rows)
    feedback = PrefixCache("B", b_rows) if arm == "selector" else None
    feedback_positions = None
    feedback_hash = None
    if feedback_global_ids is not None:
        if arm != "selector" or output_dir is None or output_dir.resolve() == WARM.resolve():
            raise ValueError("A separate selector experiment directory is required for subset feedback")
        chosen = np.asarray(feedback_global_ids, dtype=np.int64)
        positions = np.flatnonzero(np.isin(b_rows, chosen))
        if not len(chosen) or not np.array_equal(b_rows[positions], chosen):
            raise ValueError("Feedback IDs should be a nonempty, ordered subset of B")
        feedback_positions = torch.from_numpy(positions)
        b_rows = chosen
        feedback_hash = hashlib.sha256(chosen.astype("<i8").tobytes()).hexdigest()
    destination = WARM if output_dir is None else output_dir
    out, logs = destination / "models", destination / "logs"
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    final = out / (arm + ".pt")
    phi_final = out / "selector_training_only.pt"
    stats_file = logs / (arm + ".json")
    if not smoke_steps and stats_file.exists():
        complete = read_json(stats_file)
        if complete.get("feedback_sha256") != feedback_hash or complete.get("demo_targets") != target_signature:
            raise ValueError("Different feedback membership or demonstration targets at this destination")
        if complete["manifest_sha256"] == manifest_hash and complete["references_sha256"] == refs_hash and complete["checkpoint_sha256"] == sha(final):
            if arm != "selector" or complete["selector_sha256"] == sha(phi_final):
                print(arm, "already finished", flush=True)
                return
        raise RuntimeError("Existing warmup result does not match its lineage")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    theta = dgca.Adapter().cuda()
    phi = dgca.Selector().cuda() if arm == "selector" else None
    optimizer = torch.optim.SGD(theta.parameters(), lr=dgca.ADAPTER_LR, momentum=dgca.MOMENTUM,
                                weight_decay=dgca.WEIGHT_DECAY, foreach=False)
    selector_opt = torch.optim.AdamW(phi.parameters(), lr=dgca.SELECTOR_LR) if phi is not None else None
    params = tuple(theta.parameters())
    pos = torch.arange(300, device="cuda")
    phases = pos // 100
    if arm != "plain":
        refs = torch.from_numpy(np.load(SPLIT / "train_references.npy").astype("int64")).cuda()
        assert refs.shape == (len(a_rows), K)
        motion = torch.from_numpy(np.load(RANK / "motion_phase.npy", mmap_mode="r")[a_rows])
        mean = motion.mean(0, keepdim=True)
        std = motion.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
        motions = ((motion - mean) / std).cuda()
        if demo_targets is not None:
            target_for = demo_targets.bind(mean, std, pos.device)
        if phi is not None:
            texts = torch.from_numpy(np.load(RANK / "text_unit.npy", mmap_mode="r")[a_rows]).cuda()
            images = torch.from_numpy(learner.visual).cuda()
        else:
            uniform_targets = motions[refs].mean(1)

    resume_path = out / (arm + ".resume.pt")
    metrics, previous_seconds = [], 0.
    if resume_path.exists() and not smoke_steps:
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        if ck.get("feedback_sha256") != feedback_hash or ck.get("demo_targets") != target_signature:
            raise ValueError("Different feedback membership or demonstration targets in resume checkpoint")
        assert ck["arm"] == arm and ck["manifest_sha256"] == manifest_hash and ck["references_sha256"] == refs_hash
        theta.load_state_dict(ck["theta"])
        optimizer.load_state_dict(ck["optimizer"])
        if phi is not None:
            phi.load_state_dict(ck["phi"])
            selector_opt.load_state_dict(ck["selector_opt"])
        metrics = ck["metrics"]
        previous_seconds = ck["elapsed_seconds"]
    t0 = time.perf_counter()
    batches_per_epoch = math.ceil(len(a_rows) / dgca.BATCH)
    feedback_batches = math.ceil(len(b_rows) / dgca.BATCH)
    b_cycle, order_b = -1, None
    for epoch in range(len(metrics), dgca.EPOCHS):
        order_a = torch.randperm(len(a_rows), generator=torch.Generator().manual_seed(SEED + 1 + epoch))
        epoch_metrics = {"ce": [], "aux": [], "feedback_ce": [], "selector_grad": []}
        for j, ids in enumerate(order_a.split(dgca.BATCH), 1):
            step = epoch * batches_per_epoch + j
            external = phi is not None and step % dgca.META_EVERY == 0
            h, base, labels, visual = learner.batch(ids)
            delta, hint = theta.predict(h, visual, pos)
            loss = dgca.ce(base, delta, labels)
            epoch_metrics["ce"].append(loss.detach())
            if arm != "plain":
                ix = ids.cuda()
                if phi is None:
                    target = uniform_targets[ix][:, phases, :]
                else:
                    neighbors = refs[ix]
                    with torch.set_grad_enabled(external):
                        weights = phi(texts[ix], images[ix], texts[neighbors], images[neighbors], motions[neighbors])
                    if demo_targets is None:
                        averaged = (weights[..., None, None] * motions[neighbors]).sum(1)
                        target = averaged[:, phases, :]
                    else:
                        target = target_for(ix, neighbors, weights, motions, phases)
                aux = F.smooth_l1_loss(hint, target)
                epoch_metrics["aux"].append(aux.detach())
                loss = loss + dgca.AUX_WEIGHT * aux
            optimizer.zero_grad(set_to_none=True)
            if external:
                draw = step // dgca.META_EVERY - 1
                cycle, within = divmod(draw, feedback_batches)
                if cycle != b_cycle:
                    order_b = torch.randperm(len(b_rows), generator=torch.Generator().manual_seed(SEED + 10000 + cycle))
                    b_cycle = cycle
                b_ids = order_b[within * dgca.BATCH:(within + 1) * dgca.BATCH]
                feedback_ids = b_ids if feedback_positions is None else feedback_positions[b_ids]
                h_b, base_b, labels_b, visual_b = feedback.batch(feedback_ids)
                grads = torch.autograd.grad(loss, params, create_graph=True)
                fast = dgca.virtual_sgd(theta, grads, optimizer)
                delta_b = functional_call(theta, fast, (h_b, visual_b, pos))
                b_loss = dgca.ce(base_b, delta_b, labels_b)
                phi_grads = torch.autograd.grad(b_loss, tuple(phi.parameters()))
                epoch_metrics["feedback_ce"].append(b_loss.detach())
                epoch_metrics["selector_grad"].append(torch.stack([g.detach().square().sum() for g in phi_grads]).sum().sqrt())
                selector_opt.zero_grad(set_to_none=True)
                for p, g in zip(phi.parameters(), phi_grads):
                    p.grad = g.detach()
                selector_opt.step()
                for p, g in zip(params, grads):
                    p.grad = g.detach()
            else:
                loss.backward()
            optimizer.step()
            if smoke_steps and step == smoke_steps:
                assert torch.isfinite(loss).item() and all(torch.isfinite(p).all().item() for p in theta.parameters())
                if phi is not None:
                    assert max(float(v) for v in epoch_metrics["selector_grad"]) > 0
                print("smoke", arm, step, "loss", loss.item(), "seconds", time.perf_counter()-t0, flush=True)
                return
            if j % 1000 == 0:
                print("warm", arm, epoch+1, j, "/", batches_per_epoch, "CE", epoch_metrics["ce"][-1].item(), flush=True)
        record = {"epoch": epoch+1, "step": step}
        for name, values in epoch_metrics.items():
            if values:
                v = torch.stack(values)
                if not v.isfinite().all().item():
                    raise FloatingPointError(f"{arm} epoch {epoch+1}: {name}")
                record[name] = v.mean().item()
                if name == "selector_grad":
                    record["nonzero_hypergradients"] = int((v>0).sum())
                    if not record["nonzero_hypergradients"]:
                        raise ValueError("Selector did not receive a gradient.")
        metrics.append(record)
        elapsed = previous_seconds + time.perf_counter()-t0
        ck = dict(arm=arm, theta=theta.state_dict(), optimizer=optimizer.state_dict(), metrics=metrics,
                  feedback_sha256=feedback_hash,
                  manifest_sha256=manifest_hash, references_sha256=refs_hash, elapsed_seconds=elapsed)
        if demo_targets is not None:
            ck["demo_targets"] = target_signature
        if phi is not None:
            ck.update(phi=phi.state_dict(), selector_opt=selector_opt.state_dict())
        dgca.atomic_checkpoint(ck, resume_path)
        write_json(logs / (arm + ".progress.json"), dict(arm=arm, completed_epochs=len(metrics), step=step,
                   total_epochs=dgca.EPOCHS, total_steps=dgca.EPOCHS*batches_per_epoch, elapsed_seconds=elapsed))
        print("warm", arm, record, "s", round(elapsed,1), flush=True)
    assert all(torch.isfinite(p).all().item() for p in theta.parameters())
    dgca.atomic_checkpoint(dict(width=128, variant=arm, state_dict=theta.cpu().state_dict(),
                                seed=SEED, epochs=dgca.EPOCHS), final)
    stats = dict(arm=arm, variant=arm, seed=SEED, epochs=dgca.EPOCHS, steps=metrics[-1]["step"],
                 feedback_sha256=feedback_hash,
                 batch=dgca.BATCH, train_count=len(a_rows), outer_count=len(b_rows), topk=K if arm!="plain" else 0,
                 manifest_sha256=manifest_hash, references_sha256=refs_hash, checkpoint_sha256=sha(final),
                 adapter_lr=dgca.ADAPTER_LR, adapter_momentum=dgca.MOMENTUM, adapter_wd=dgca.WEIGHT_DECAY,
                 aux_weight=dgca.AUX_WEIGHT if arm!="plain" else 0, meta_every=dgca.META_EVERY if phi else None,
                 selector_lr=dgca.SELECTOR_LR if phi else None, outer_updates=metrics[-1]["step"]//dgca.META_EVERY if phi else 0,
                 adapter_parameters=sum(p.numel() for p in theta.parameters()),
                 selector_parameters=sum(p.numel() for p in phi.parameters()) if phi else 0,
                 train_seconds=previous_seconds+time.perf_counter()-t0, epochs_history=metrics)
    if demo_targets is not None:
        stats["demo_targets"] = target_signature
    if phi is not None:
        assert all(torch.isfinite(p).all().item() for p in phi.parameters())
        dgca.atomic_checkpoint(dict(state_dict=phi.cpu().state_dict(), mean=mean, std=std), phi_final)
        stats["selector_sha256"] = sha(phi_final)
    write_json(stats_file, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "pack", "setup", "fit"))
    parser.add_argument("arm", nargs="?", choices=("plain", "uniform", "selector"))
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    if args.action in ("prepare", "setup"):
        prepare()
    if args.action in ("pack", "setup"):
        pack()
    if args.action == "fit":
        if not args.arm:
            parser.error("fit requires an arm")
        fit(args.arm, args.smoke_steps)
