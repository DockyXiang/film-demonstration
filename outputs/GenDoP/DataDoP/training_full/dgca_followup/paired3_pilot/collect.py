"""Collect three paired baseline/behaviour draws per shot at deployment strength."""
import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[4]))
from writer_lock import lock_writer

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import calibrate_strengths as cal

cl, ev, refs = cal.cl, cal.ev, cal.refs
CHECKPOINT = OUT.parent / "event/training/round1/models/adapter.pt"
ALPHA = 0.5
BATCH = 16
N_DRAWS = 3


def rank(text):
    return hashlib.sha256(text.encode()).digest()


def balanced(rows, count):
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source_id"]].append(r["clip_id"])
    sources = sorted(by_source, key=lambda s: rank("paired3-pilot-draw/" + s))
    for group in by_source.values():
        group.sort(key=lambda k: rank("paired3-pilot-shot/" + k))
    choices = [by_source[s][i] for i in range(max(map(len, by_source.values())))
               for s in sources if i < len(by_source[s])][:count]
    assert len(set(choices)) == count
    return sorted(choices)


def prepare():
    a, b, held = cal.partition()
    order = sorted({r["source_id"] for r in b}, key=lambda s: rank("paired3-pilot-source/" + s))
    assert len(order) == 206
    meta_sources = set(order[:103])
    b_meta = [r for r in b if r["source_id"] in meta_sources]
    b_select = [r for r in b if r["source_id"] not in meta_sources]
    groups = [set(r["source_id"] for r in rows) for rows in (a, b_meta, b_select, held)]
    assert all(not (left & right) for i, left in enumerate(groups) for right in groups[i+1:])
    file_digest = ev.digest(CHECKPOINT)
    assert file_digest == cal.read(CHECKPOINT.parent.parent / "training.json")["outputs"]["adapter.pt"]
    cohort = dict(A=balanced(a, 1024), B_meta=balanced(b_meta, 256), B_select=balanced(b_select, 256),
                  source_split="first 103 / last 103 of B_feedback sources, sorted by SHA256(paired3-pilot-source/<source>)",
                  shot_sampling="cycle sources before selecting second shots, SHA256 ordering; then sort by clip_id",
                  counts=dict(A=1024, B_meta=256, B_select=256), checkpoint_sha256=file_digest, alpha=ALPHA,
                  backbone_sha256=ev.BACKBONE, seeds="baselines.reference_seed(clip_id, j) for j=0,1,2",
                  manifest_sha256=ev.digest(ev.MANIFEST), reference_archive_sha256=cal.read(refs.OUT / "complete.json")["costs_sha256"])
    path = OUT / "cohort.json"
    if path.exists() and cal.read(path) != cohort:
        raise ValueError("Cohort or input fingerprint changed")
    ev.save(path, cohort)
    return cohort, {r["clip_id"]:r for r in a+b}


def saved(path, seed, key, fingerprint, cohort_hash):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as d:
        assert (str(d["clip_id"]), int(d["seed"]), str(d["checkpoint_sha256"]), str(d["cohort_sha256"])) == (
            key, seed, fingerprint, cohort_hash)
        assert float(d["alpha"]) == ALPHA and np.isfinite([d["baseline_cost"],d["measure"][0]]).all()
    return True


def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    started = time.perf_counter()
    cohort, by_key = prepare()
    cohort_hash = ev.digest(OUT / "cohort.json")
    raw_hash = cohort["checkpoint_sha256"]
    reference_bank = refs.load_costs()
    assert ev.weights("baseline")[1] == ev.BACKBONE
    model = ev.july.old.build_model(geometry_token_offset=0)
    raw = ev.july.load_adapter(CHECKPOINT).eval()
    half = cl.scaled_adapter(raw, ALPHA).eval()
    cl.check_scaling(raw, half, ALPHA)
    adapter = half.requires_grad_(False).cuda()
    assert not any(p.requires_grad for p in model.parameters())
    root = OUT / "samples"
    done = differences = 0
    total = (len(cohort["A"]) + len(cohort["B_meta"])) * N_DRAWS
    max_delta = 0.
    parity = False
    for split in ("A", "B_meta"):
        keys = cohort[split]
        for i in range(0,len(keys), BATCH):
            ids = keys[i:i+BATCH]
            prompts = [by_key[k]["movement"] for k in ids]
            truth, images = [], []
            for key in ids:
                with np.load(cl.DATA / "features" / (key + ".npz"), allow_pickle=False) as f:
                    truth.append(f["c2w"])
                    images.append(f["visual"])
            for j in range(N_DRAWS):
                seeds = [refs.reference_seed(key, j) for key in ids]
                paths = [root/split/k/f"rep{j}.npz" for k in ids]
                cached = [saved(p,s,k,raw_hash,cohort_hash) for p,s,k in zip(paths,seeds,ids)]
                if not all(cached) or not parity:
                    baseline_sequences = ev.july.rollout(model,prompts,seeds,"july")
                    data = cl.sampling.collect(model,adapter,list(zip(prompts, images)),seeds)
                    assert all(np.isfinite(data[k]).all() for k in ("h","logits","behavior_logp"))
                    support = np.unpackbits(data["support_bits"],axis=-1,count=260,bitorder="little")
                    assert np.take_along_axis(support,data["native_ids"][:,:300,None],axis=-1).all()
                    if not parity:
                        ordinary = ev.july.rollout(model,prompts,seeds,"july",adapter,torch.from_numpy(data["visual"]).cuda())
                    for n, (key,path) in enumerate(zip(ids,paths)):
                        seq = data["native_ids"][n]
                        eos = np.flatnonzero(seq == model.opt.eos_token_id)
                        length = int(eos[0]+1) if eos.size else len(seq)
                        if not parity:
                            np.testing.assert_array_equal(seq[:length],ordinary[n])
                        baseline_cost = float(cl.pilot.trajectory_cost(baseline_sequences[n],truth[n])[0])
                        measured = np.array(cl.pilot.trajectory_cost(seq[:length],truth[n]),dtype=np.float64)
                        assert np.isfinite([baseline_cost,measured[0]]).all()
                        if cached[n]:
                            with np.load(path,allow_pickle=False) as prior:
                                np.testing.assert_array_equal(prior["native_ids"],seq)
                                assert float(prior["baseline_cost"]) == baseline_cost
                        else:
                            cl.atomic_npz(path, **{k:v[n] for k,v in data.items()}, length=length, seed=seeds[n],
                                          checkpoint_sha256=raw_hash, cohort_sha256=cohort_hash, alpha=ALPHA,
                                          baseline_cost=baseline_cost, measure=measured, clip_id=key, round=2, repeat=j)
                    if not parity:
                        delta = [abs(reference_bank[k][j]-float(cl.pilot.trajectory_cost(s,t)[0]))
                                 for k,s,t in zip(ids,baseline_sequences,truth)]
                        ev.save(OUT/"sampling_parity.json",dict(draws=len(ids), alpha=ALPHA, root_index=j,
                                candidate_tokens_exact=True,baseline_archive_cost_matches=sum(v<=1e-10 for v in delta),
                                archive_max_abs_difference=max(delta),baseline_replayed_for_all=True))
                        parity = True
                for k, path in zip(ids,paths):
                    with np.load(path, allow_pickle=False) as d:
                        delta = abs(float(d["baseline_cost"]) - reference_bank[k][j])
                        differences += int(delta > 1e-10)
                        max_delta = max(max_delta,delta)
                done += len(ids)
            info = dict(split=split,draws_done=done,draws_total=total,
                        archive_differences=differences,seconds=round(time.perf_counter()-started,1))
            ev.save(OUT/"collection_progress.json",info)
            if i%(BATCH*4) == 0 or i+BATCH>=len(keys):
                print(info,flush=True)
    assert parity and done == total
    ev.save(OUT/"collection_complete.json",dict(state="complete",shots=total//N_DRAWS,draws=done,
            alpha=ALPHA,checkpoint_sha256=raw_hash,cohort_sha256=cohort_hash,same_batch_baseline=True,
            archive_cost_differences=differences,max_abs_archive_difference=max_delta,
            seconds=round(time.perf_counter()-started,1)))
    print("Paired collection complete",flush=True)


if __name__ == "__main__":
    with (OUT/"collect.lock").open("a+b") as lock:
        if lock.seek(0,2) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        lock_writer(lock.fileno())
        run()
