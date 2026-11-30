"""Stage-wise diagnostic on a predeclared, source-balanced B-feedback subset."""
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
FOLLOW = OUT.parents[1]
sys.path.insert(0, str(FOLLOW))
import calibrate_strengths as cal
from metric_full import enc, encode_set

ev, cl, val = cal.ev, cal.cl, cal.val
EVENT = FOLLOW / "event"
SALT = "feedback-stage-probe-v1"
ROOT = 20261125041
ALPHA = .5


def select_rows():
    a, feedback, held = cal.partition()
    groups = defaultdict(list)
    for row in feedback:
        groups[row["source_id"]].append(row)
    def stable(key):
        return hashlib.sha256(f"{SALT}/{key}".encode()).digest()
    order = sorted(groups, key=stable)
    for rows in groups.values():
        rows.sort(key=lambda r: stable(r["clip_id"]))
    # Cycle through sources before selecting a second clip from any source.
    sample = [groups[s][j] for j in range(max(map(len, groups.values())))
              for s in order if j < len(groups[s])][:256]
    assert len(set(r["clip_id"] for r in sample)) == len(sample) == 256
    assert set(order).isdisjoint({r["source_id"] for r in a + held})
    return sorted(sample, key=lambda r: r["clip_id"]), feedback


def angle(pose):
    rots = pose[:, :3, :3]
    return float(np.rad2deg(Rotation.from_matrix(rots[:-1].transpose(0, 2, 1) @ rots[1:]).magnitude()).sum())


def main():
    rows, feedback = select_rows()
    keys = [r["clip_id"] for r in rows]
    seeds = [val.seed_for(ROOT, k) for k in keys]
    raw = {"warmup": EVENT / "warmup/models/selector.pt",
           **{f"round{i}": EVENT / f"training/round{i}/models/adapter.pt" for i in (1,2)}}
    hashes = {"baseline": ev.weights("baseline")[1], **{name: ev.digest(path) for name,path in raw.items()}}
    assert hashes["baseline"] == ev.BACKBONE
    assert hashes["warmup"] == cal.read(EVENT / "warmup/logs/selector.json")["checkpoint_sha256"]
    for i in (1,2):
        assert hashes[f"round{i}"] == cal.read(EVENT / f"training/round{i}/training.json")["outputs"]["adapter.pt"]
    cohort = dict(keys=keys, sources=[r["source_id"] for r in rows], seeds=seeds, root=ROOT, salt=SALT,
                  alpha=ALPHA, model_sha256=hashes, manifest_sha256=ev.digest(ev.MANIFEST))
    ev.save(OUT / "cohort.json", cohort)
    model = ev.july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    # Match one original baseline training-reference batch with its archived seeds.
    archived = cal.refs.load_costs()
    offset = (-19314) % cal.BATCH
    peers = feedback[offset:offset + cal.BATCH]
    assert len(peers) == cal.BATCH
    probe_seqs = ev.july.rollout(model, [r["movement"] for r in peers],
                                 [cal.refs.reference_seed(r["clip_id"],0) for r in peers], "july")
    for r,seq in zip(peers,probe_seqs, strict=True):
        k = r["clip_id"]
        with np.load(ev.DATA / "features" / (k + ".npz")) as f:
            np.testing.assert_allclose(cal.metric(seq,f["c2w"],True), archived[k][0],rtol=0,atol=1e-10)
    print("Historical baseline parity passed; starting generation", flush=True)
    truth, images = [], []
    for k in keys:
        with np.load(ev.DATA / "features" / (k + ".npz")) as f:
            truth.append(f["c2w"])
            images.append(f["visual"])
    images = torch.from_numpy(np.stack(images)).cuda()
    outputs, status, metrics = {}, {k:{} for k in keys}, {}
    for name in hashes:
        adapter = None
        if name != "baseline":
            src = ev.july.load_adapter(raw[name]).eval()
            adapter = cl.scaled_adapter(src,ALPHA).eval()
            cl.check_scaling(src,adapter,ALPHA)
            if name == "round2":
                deployed = ev.july.load_adapter(EVENT / "training/models/half.pt").state_dict()
                assert all(torch.equal(deployed[k],v) for k,v in adapter.state_dict().items())
            adapter = adapter.cuda()
        paths = np.full((len(rows),301),-1,np.int16)
        lens = np.zeros(len(rows),np.int16)
        costs, turns = [], []
        for i in range(0,len(rows),cal.BATCH):
            sl = slice(i,i+cal.BATCH)
            seqs = ev.july.rollout(model,[r["movement"] for r in rows[sl]],seeds[sl],"july",
                                  adapter, None if adapter is None else images[sl])
            for j, seq in enumerate(seqs,i):
                paths[j,:len(seq)], lens[j] = seq, len(seq)
                pose, reason = ev.july.decode(seq,"july")
                outputs[name,keys[j]], status[keys[j]][name] = (pose,reason), reason
                costs.append(cal.metric(seq, truth[j], True))
                if pose is not None:
                    turns.append(angle(pose))
        cl.atomic_npz(OUT / (name + ".npz"), ids=keys, seeds=seeds, native=paths, lengths=lens, costs=costs)
        metrics[name] = dict(mean_geometry=float(np.mean(costs)),mean_generated_turn_deg=float(np.mean(turns)),
                             valid_for_turn=len(turns))
        print(name,metrics[name],flush=True)
    del model, adapter, images
    torch.cuda.empty_cache()
    keep = [r for r in rows if set(status[r["clip_id"]].values()) <= {"valid","early_eos_or_wrong_length"}]
    def pred_reader(name,key,weight):
        assert weight == hashes[name]
        return outputs[name,key]
    four, fallback = encode_set(keep,hashes,status,pred_reader,ev.reference,OUT)
    result = dict(sample_root=ROOT,shots=len(rows),sources=len(set(cohort["sources"])),
                  source_shot_histogram=dict(Counter(Counter(cohort["sources"]).values())),
                  common_scored=len(keep), evaluator_seed=enc.RNG_SEED, evaluator_sha256=enc.HASH,
                  fallback=fallback, reference_mean_turn_deg=float(np.mean([angle(t) for t in truth])),
                  cohort_sha256=val.hash_json(cohort), archive_parity_shots=len(peers),
                  methods={k:{**four[k],**metrics[k]} for k in hashes})
    ev.save(OUT / "scores.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    main()
