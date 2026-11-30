"""Two rounds of sampled-prefix training on the source-disjoint full DataDoP split."""
import argparse
import csv
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
PILOT = DATA.parent / "pilot1200"
sys.path.insert(0, str(PILOT / "closedloop/scripts"))
import sample_training as sampling
import train_closedloop as pilot
from calibrate_strength import scaled_adapter, check_scaling

ARMS = ("plain", "uniform", "selector")
GEN_BATCH = 16
TRAIN_BATCH = 4


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    temp.replace(path)


def verify_cache(path, fingerprint, seed):
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if int(data["seed"]) == seed and str(data["checkpoint_sha256"]) == fingerprint:
                    return data["measure"]
        except (OSError, ValueError, KeyError, EOFError):
            pass
    return None


def collect_split(model, adapter, rows, split, folder, round_number, fingerprint, status_path):
    # The training reference enters only after collect() has completed the full rollout.
    paths, measures = [], []
    started = time.perf_counter()
    new_count = 0
    parity_checked = False
    for start in range(0, len(rows), GEN_BATCH):
        peers = rows[start:start + GEN_BATCH]
        ids = [r["clip_id"] for r in peers]
        seeds = [sampling.seed_for(k, round_number) for k in ids]
        batch_paths = [folder / split / (k + ".npz") for k in ids]
        cached = [verify_cache(p, fingerprint, seed) for p, seed in zip(batch_paths, seeds)]
        if any(v is None for v in cached):
            requests = [(r["movement"], r["raw_visual"]) for r in peers]
            data = sampling.collect(model, adapter, requests, seeds)
            for k in ("behavior_logp", "h", "logits"):
                if not np.isfinite(data[k]).all():
                    raise ValueError(f"Nonfinite {k} at {ids}")
            support = np.unpackbits(data["support_bits"], axis=-1, count=260, bitorder="little")
            if not np.take_along_axis(support, data["native_ids"][:, :300, None], axis=-1).all():
                raise ValueError("A sampled token is outside its behavior distribution.")
            if not parity_checked:
                reference = sampling.rollout(model, [s[0] for s in requests], seeds, "july", adapter,
                                            torch.from_numpy(data["visual"]).cuda())
            cached = []
            for j, (key, path, seed) in enumerate(zip(ids, batch_paths, seeds)):
                sequence = data["native_ids"][j]
                eos = np.flatnonzero(sequence == model.opt.eos_token_id)
                length = int(eos[0] + 1) if len(eos) else len(sequence)
                if not parity_checked:
                    np.testing.assert_array_equal(sequence[:length], reference[j])
                with np.load(DATA / "features" / (key + ".npz"), allow_pickle=False) as truth:
                    measure = np.asarray(pilot.trajectory_cost(sequence[:length], truth["c2w"]), dtype=np.float64)
                if not np.isfinite(measure[0]):
                    raise ValueError(f"Nonfinite geometric cost for {key}")
                atomic_npz(path, **{k: v[j] for k, v in data.items()}, length=length, seed=seed, clip_id=key,
                           checkpoint_sha256=fingerprint, round=round_number, measure=measure)
                cached.append(measure)
            parity_checked = True
            new_count += len(peers)
        paths.extend(batch_paths)
        measures.extend(cached)
        if start % (GEN_BATCH * 10) == 0 or len(paths) == len(rows):
            state = dict(stage="sampling", round=round_number, split=split, processed=len(paths), total=len(rows),
                         new=new_count, seconds=round(time.perf_counter()-started, 2))
            write_json(status_path, state)
            print(f"round {round_number} {split}: {len(paths)}/{len(rows)}", flush=True)
    bank = SampleRows(paths, measures)
    write_json(folder / split / "summary.json", dict(count=len(rows), batch_size=GEN_BATCH, new=new_count,
               checkpoint_sha256=fingerprint, seconds=time.perf_counter()-started, **bank.stats))
    return bank


class SampleRows(pilot.SampledBank):
    """Keep paths and scores in RAM; use the original minibatch loader for sampled states."""
    def __init__(self, paths, measures):
        self.paths = paths
        cost, pos, deg, valid = np.asarray(measures, dtype=np.float64).T
        assert np.isfinite(cost).all() and len(cost) > 1
        self.advantages = torch.tensor(cost - (cost.sum() - cost) / (len(cost) - 1), dtype=torch.float32)
        self.stats = dict(valid=int(valid.sum()), mean_cost=float(cost.mean()),
                          mean_position=float(np.nanmean(pos)) if np.any(valid) else None,
                          mean_angle_deg=float(np.nanmean(deg)) if np.any(valid) else None)


class Teachers:
    def __init__(self, rows, global_ids, *, smoke=False):
        self.rows = rows
        self.arrays = {} if smoke else {k: np.load(ROOT / f"cache/A/{k}.npy", mmap_mode="r")
                                        for k in ("h", "logits", "tokens")}
        assert all(len(v) == len(rows) for v in self.arrays.values())
        self.image, self.text, self.motion = (torch.from_numpy(np.load(DATA / "ranking" / (key + ".npy"),
                                               mmap_mode="r")[global_ids]).cuda()
            for key in ("image_unit", "text_unit", "motion_phase"))

    def batch(self, ids):
        if self.arrays:
            fields = {k: torch.from_numpy(v[ids.numpy()]).cuda() for k, v in self.arrays.items()}
        else:
            stacks = {k: [] for k in ("h", "logits", "tokens")}
            for i in ids:
                with np.load(DATA / "features" / (self.rows[int(i)]["clip_id"] + ".npz")) as f:
                    for k in stacks:
                        stacks[k].append(f[k])
            fields = {k: torch.from_numpy(np.stack(v)).cuda() for k, v in stacks.items()}
        fields["tokens"] = fields["tokens"].long()
        fields["visual"] = self.image[ids.cuda()]
        return fields


def permutations(n, seed):
    generator = torch.Generator().manual_seed(seed)
    while True:
        yield from torch.randperm(n, generator=generator).split(TRAIN_BATCH)


def train(arm, number, init_adapter, init_selector, teacher, a, b, refs, dest, status_path, *, demo_targets=None):
    started = time.perf_counter()
    torch.manual_seed(pilot.SEED + number)
    adapter = pilot.load_adapter(init_adapter).train().cuda()
    opt = torch.optim.SGD(adapter.parameters(), lr=pilot.LR, momentum=.9, weight_decay=1e-4, foreach=False)
    selector = None
    if arm == "selector":
        state = torch.load(init_selector, map_location="cpu", weights_only=True)
        selector = pilot.Selector().train().cuda()
        selector.load_state_dict(state["state_dict"])
        meta_opt = torch.optim.AdamW(selector.parameters(), lr=pilot.SELECTOR_LR)
        mean, std = state["mean"].cuda(), state["std"].cuda()
        motion = (teacher.motion - mean) / std
    elif arm == "uniform":
        # The warm selector stores these A-only CPU reductions in its checkpoint.
        # Derive the very same statistics without needing a selector in this arm.
        cpu_motion = teacher.motion.cpu()
        mean = cpu_motion.mean(0, keepdim=True).cuda()
        std = cpu_motion.std(0, keepdim=True, unbiased=False).clamp_min(1e-6).cuda()
        motion = (teacher.motion - mean) / std
        avg_motion = motion[refs].mean(1)
    if number == 2:
        state_opt = torch.load(init_adapter.parent / "optimizers.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(state_opt["adapter"])
        if selector is not None:
            meta_opt.load_state_dict(state_opt["selector"])
    pos = torch.arange(300, device="cuda")
    phase = pos // 100
    if demo_targets is not None:
        if selector is None:
            raise ValueError("Customized demonstration targets require the selector")
        target_for = demo_targets.bind(mean, std, pos.device)
    params = tuple(adapter.parameters())
    sampler_seed = pilot.SEED + 100 * number
    batches = torch.randperm(len(a.paths), generator=torch.Generator().manual_seed(sampler_seed)).split(TRAIN_BATCH)
    b_order = permutations(len(b.paths), sampler_seed + 1) if b is not None else None
    records = []
    for step, ids in enumerate(batches, 1):
        outer = selector is not None and step % 4 == 0
        sampled = a.batch(ids)
        truth = teacher.batch(ids)
        delta, hint = adapter.predict(sampled["h"], sampled["visual"], pos)
        actor = pilot.actor(sampled, delta)
        teacher_ce = pilot.ce(truth["logits"], adapter(truth["h"], truth["visual"], pos), truth["tokens"])
        loss = pilot.ACTOR_WEIGHT * actor + pilot.TEACHER_WEIGHT * teacher_ce
        record = dict(step=step, actor=actor.item(), anchor_ce=teacher_ce.item())
        if arm != "plain":
            ix = ids.cuda()
            if arm == "uniform":
                target = avg_motion[ix][:, phase, :]
            else:
                neighbors = refs[ix]
                with torch.set_grad_enabled(outer):
                    weights = selector(teacher.text[ix], teacher.image[ix], teacher.text[neighbors],
                                       teacher.image[neighbors], motion[neighbors])
                if demo_targets is None:
                    averaged = (weights[..., None, None] * motion[neighbors]).sum(1)
                    target = averaged[:, phase, :]
                else:
                    target = target_for(ix, neighbors, weights, motion, phase)
            hint_error = F.smooth_l1_loss(hint, target, reduction="none").mean(-1)
            hint_loss = (hint_error * sampled["mask"]).sum() / sampled["mask"].sum()
            loss = loss + pilot.HINT_WEIGHT * hint_loss
            record["auxiliary"] = hint_loss.item()
        opt.zero_grad(set_to_none=True)
        if outer:
            grads = torch.autograd.grad(loss, params, create_graph=True)
            fast = pilot.virtual_sgd(adapter, grads, opt)
            feedback = b.batch(next(b_order))
            scores = functional_call(adapter, fast, (feedback["h"], feedback["visual"], pos))
            objective = pilot.actor(feedback, scores)
            phi = tuple(selector.parameters())
            meta_grads = torch.autograd.grad(objective, phi)
            record.update(outer_actor=objective.item(), selector_gradient=torch.stack(
                [g.detach().square().sum() for g in meta_grads]).sum().sqrt().item())
            meta_opt.zero_grad(set_to_none=True)
            for p, g in zip(phi, meta_grads):
                p.grad = g.detach()
            meta_opt.step()
            for p, g in zip(params, grads):
                p.grad = g.detach()
        else:
            loss.backward()
        if not np.isfinite(list(record.values())).all():
            raise FloatingPointError(f"Nonfinite loss at {arm} round {number}, step {step}")
        opt.step()
        records.append(record)
        if step % 100 == 0 or step == len(batches):
            write_json(status_path, dict(stage="updating", round=number, step=step, total=len(batches),
                                         seconds=round(time.perf_counter()-started,2)))
            print(f"round {number} updates {step}/{len(batches)}", flush=True)
    if not all(torch.isfinite(p).all() for p in params):
        raise FloatingPointError("Nonfinite adapter checkpoint")
    dest.mkdir(parents=True, exist_ok=True)
    pilot.atomic_checkpoint(dict(width=128, state_dict=adapter.cpu().state_dict(), variant=arm, round=number,
                                 seed=pilot.SEED), dest / "adapter.pt")
    opt_state = {"adapter": opt.state_dict()}
    if selector is not None:
        if not all(torch.isfinite(p).all() for p in selector.parameters()):
            raise FloatingPointError("Nonfinite selector checkpoint")
        pilot.atomic_checkpoint(dict(state_dict=selector.cpu().state_dict(), mean=mean.cpu(), std=std.cpu()),
                                dest / "selector_training_only.pt")
        opt_state["selector"] = meta_opt.state_dict()
    pilot.atomic_checkpoint(opt_state, dest / "optimizers.pt")
    norms = [r["selector_gradient"] for r in records if "selector_gradient" in r]
    return dict(adapter_updates=len(records), selector_updates=len(norms), nonzero_hypergradients=sum(x > 0 for x in norms),
                seconds=time.perf_counter()-started, records=records)


def finish_half(path, output, arm):
    full = pilot.load_adapter(path).cpu().eval()
    half = scaled_adapter(full, .5)
    output.parent.mkdir(parents=True, exist_ok=True)
    pilot.atomic_checkpoint(dict(width=128, state_dict=half.state_dict(), variant=arm, seed=pilot.SEED,
                                 residual_strength=.5, source_sha256=digest(path)), output)
    loaded = pilot.load_adapter(output)
    check_scaling(full, loaded, .5)
    for k, tensor in full.state_dict().items():
        expected = tensor * .5 if k in ("correction.2.bias", "correction.2.weight") else tensor
        assert torch.equal(loaded.state_dict()[k], expected)


def run(arm):
    groups = read_rows(ROOT / "data/manifest.csv")
    a_rows = [r for r in groups if r["split"] == "A"]
    b_rows = [r for r in groups if r["split"] == "B"]
    index = read_rows(DATA / "ranking/clip_index.csv")
    assert [r["clip_id"] for r in groups] == [r["clip_id"] for r in index]
    split_hash = digest(ROOT / "data/manifest.csv")
    cache_meta = json.loads((ROOT / "cache/complete.json").read_text())
    split_meta = json.loads((ROOT / "data/split_audit.json").read_text())
    assert cache_meta["manifest_sha256"] == split_meta["manifest_sha256"] == split_hash
    assert split_meta["references_sha256"] == digest(ROOT / "data/train_references.npy")
    lookup = {r["clip_id"]: (i, r) for i, r in enumerate(index)}
    # Generation inputs are restricted to the public Movement and query first frame.
    # Load the exact raw image feature used in standalone inference (not any trajectory term).
    for row in (a_rows + b_rows if arm == "selector" else a_rows):
        i, original = lookup[row["clip_id"]]
        assert row["source_id"] == original["source_id"] and int(row["global_index"]) == i
        row["movement"] = original["movement"]
        with np.load(DATA / "features" / (row["clip_id"] + ".npz"), allow_pickle=False) as feat:
            row["raw_visual"] = feat["visual"]
    teacher = Teachers(a_rows, np.array([lookup[r["clip_id"]][0] for r in a_rows]))
    refs_path = ROOT / "data/train_references.npy"
    refs = None
    if arm != "plain":
        raw_refs = np.load(refs_path).astype(np.int64)
        source_a = np.array([r["source_id"] for r in a_rows])
        assert raw_refs.shape == (len(a_rows),32) and ((raw_refs>=0)&(raw_refs<len(a_rows))).all()
        assert not (source_a[raw_refs] == source_a[:,None]).any()
        refs = torch.from_numpy(raw_refs).cuda()
    warm = ROOT / "warmup/models"
    home = ROOT / "closedloop" / arm
    home.mkdir(parents=True,exist_ok=True)
    status = home / "progress.json"
    contract = dict(version=1, arm=arm, seed=pilot.SEED, manifest_sha256=split_hash,
                    candidates_sha256=digest(refs_path) if refs is not None else None,
                    warm_adapter_sha256=digest(warm / (arm + ".pt")),
                    warm_selector_sha256=digest(warm / "selector_training_only.pt") if arm=="selector" else None,
                    sample_batch=GEN_BATCH, train_batch=TRAIN_BATCH, training_residual_strength=1,
                    inference_residual_strength=.5)
    contract_path = home / "protocol.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError(f"Mismatching closed-loop run already exists under {home}")
    write_json(contract_path, contract)
    if (home / "complete.json").exists():
        final = json.loads((home / "complete.json").read_text())
        if (final["split_sha256"] == split_hash and final["residual_strength"] == .5
                and final["full_sha256"] == digest(home / "round2/models/adapter.pt")
                and final["half_sha256"] == digest(home / "models/half.pt")):
            print(f"Reused verified completed {arm} closed-loop training.", flush=True)
            return
    init_adapter, init_selector = warm / (arm + ".pt"), warm / "selector_training_only.pt"
    backbone = None
    for number in (1, 2):
        folder = home / f"round{number}"
        report = folder / "training.json"
        dest = folder / "models"
        source_sha = digest(init_adapter)
        if report.exists():
            saved = json.loads(report.read_text())
            assert saved["input_sha256"] == source_sha and saved["output_sha256"] == digest(dest / "adapter.pt")
        else:
            if backbone is None:
                backbone = sampling.old.build_model(geometry_token_offset=0)
                assert all(not p.requires_grad for p in backbone.parameters())
            sampler = pilot.load_adapter(init_adapter).requires_grad_(False).eval().cuda()
            a = collect_split(backbone, sampler, a_rows, "A", folder, number, source_sha, status)
            b = collect_split(backbone, sampler, b_rows, "B", folder, number, source_sha, status) if arm=="selector" else None
            del sampler
            summary = train(arm, number, init_adapter, init_selector, teacher, a, b, refs, dest, status)
            write_json(report, dict(round=number, arm=arm, input_sha256=source_sha,
                output_sha256=digest(dest/"adapter.pt"), split_sha256=split_hash, A=a.stats, B=b.stats if b else None, **summary))
        init_adapter, init_selector = dest / "adapter.pt", dest / "selector_training_only.pt"
    output = home / "models/half.pt"
    finish_half(init_adapter, output, arm)
    final = dict(state="complete", arm=arm, split_sha256=split_hash, full_sha256=digest(init_adapter),
                 half_sha256=digest(output), residual_strength=.5)
    write_json(home/"complete.json",final)
    write_json(status,final)


def smoke():
    source = PILOT / "aligned/models"
    index = {r["clip_id"]: (i,r) for i,r in enumerate(read_rows(DATA/"ranking/clip_index.csv"))}
    manifest = read_rows(PILOT/"data/manifest.csv")
    sample_root = PILOT / "closedloop/round1"
    groups = {s: sorted((r for r in manifest if r["split"]==s), key=lambda r: r["clip_id"])[:n]
              for s,n in (("A",36),("B",12))}
    for rows in groups.values():
        for row in rows:
            _, raw = index[row["clip_id"]]
            row["movement"] = raw["movement"]
            with np.load(DATA/"features"/(row["clip_id"]+".npz")) as f:
                row["raw_visual"] = f["visual"]
    teacher = Teachers(groups["A"], np.array([index[r["clip_id"]][0] for r in groups["A"]]),smoke=True)
    source_ids = [r["source_id"] for r in groups["A"]]
    assert len(set(source_ids))==len(source_ids)
    sim = teacher.text@teacher.text.T + teacher.image@teacher.image.T
    sim.fill_diagonal_(-torch.inf)
    refs=sim.argsort(dim=1,descending=True,stable=True)[:,:32]
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp=Path(tmp)
        model=sampling.old.build_model(geometry_token_offset=0)
        adapter=pilot.load_adapter(source/"meta.pt").cuda()
        fresh=collect_split(model,adapter,groups["A"][:4],"A",tmp,1,digest(source/"meta.pt"),tmp/"progress.json")
        resumed=collect_split(model,adapter,groups["A"][:4],"A",tmp,1,digest(source/"meta.pt"),tmp/"progress.json")
        assert fresh.stats == resumed.stats and json.loads((tmp/"A/summary.json").read_text())["new"]==0
        del model, adapter
        banks={}
        for s,rows in groups.items():
            paths,measures=[],[]
            for row in rows:
                key=row["clip_id"]
                path=sample_root/s/(key+".npz")
                paths.append(path)
                with np.load(path) as data, np.load(DATA/"features"/(key+".npz")) as truth:
                    measures.append(pilot.trajectory_cost(data["native_ids"][:int(data["length"])],truth["c2w"]))
            banks[s]=SampleRows(paths,measures)
        for arm in ARMS:
            dest=tmp/arm
            report=train(arm,1,source/"meta.pt",source/"selector_training_only.pt",teacher,banks["A"],
                         banks["B"] if arm=="selector" else None,refs,dest,tmp/"progress.json")
            assert report["adapter_updates"]==9 and report["nonzero_hypergradients"]==(2 if arm=="selector" else 0)
            res=train(arm,2,dest/"adapter.pt",dest/"selector_training_only.pt",teacher,banks["A"],
                      banks["B"] if arm=="selector" else None,refs,dest/"next",tmp/"progress.json")
            assert res["adapter_updates"]==9
            finish_half(dest/"next/adapter.pt",dest/"half.pt",arm)
        print("Verified free sampling, restart, both optimizer rounds and half-weight parity for all arms.",flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm",choices=(*ARMS,"smoke"))
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    smoke() if args.arm=="smoke" else run(args.arm)
