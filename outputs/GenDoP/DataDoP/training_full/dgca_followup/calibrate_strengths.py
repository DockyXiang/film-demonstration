"""Free-running DGCA calibration on B-feedback and evaluation on the held B sources."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from writer_lock import lock_writer

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
PAIR = FULL / "paired_win"
sys.path.insert(0, str(PAIR))
import baselines as refs
import validate_pair as val
from pair_data import partition

cl, ev = refs.cl, val.ev
CURRENT = PAIR / "training/round2/models/adapter.pt"
GRID = (0.25, 0.5, 0.75)
BATCH = 16


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def identifier(value):
    return val.hash_json(value)


def metric(seq, truth, calibration):
    if calibration:
        return cl.pilot.trajectory_cost(seq, truth)[0]
    prediction, _ = ev.july.decode(seq, "july")
    if prediction is None:
        return 6.0
    v = ev.july.old.geometry_metrics(prediction, truth)
    return v["position_ade"] + v["rotation_deg"] / 180


def cached_holdout(rows, seeds, arm="baseline"):
    config = read(PAIR / "validation/protocol.json")
    if (config["roots"] != list(val.ROOTS) or config["batch"] != BATCH
        or config["manifest_sha256"] != ev.digest(ev.MANIFEST)
        or config["cohort_sha256"] != identifier(rows)
        or config["weights"]["baseline"] != ev.BACKBONE):
        raise ValueError("Prior validation protocol disagrees with current held-out cohort")
    tag = identifier(config)
    archived = np.empty(seeds.shape, dtype=np.float64)
    for j, root in enumerate(val.ROOTS):
        for start in range(0, len(rows), BATCH):
            sl = slice(start, start + BATCH)
            obj = read(PAIR / f"validation/batches/{arm}/{root}/{start:06d}.json")
            if (obj["contract"] != tag or obj["arm"] != arm
                or obj["ids"] != [r["clip_id"] for r in rows[sl]]
                or obj["seeds"] != seeds[sl, j].tolist()):
                raise ValueError("Wrong prior validation batch")
            archived[sl,j] = [record["cost"] for record in obj["records"]]
    return archived


def data(calibration):
    a, b, hold = partition()
    assert not ({r["source_id"] for r in b} & {r["source_id"] for r in hold})
    if calibration:
        bank = refs.load_costs()
        # Original reference batches concatenate A followed by B. Include the last
        # two A rows as context for the first batch, then discard their results.
        pad = len(a) % BATCH
        rows = (a[-pad:] if pad else []) + b
        seeds = np.asarray([[refs.reference_seed(r["clip_id"], j) for j in range(3)] for r in rows])
        baseline = np.asarray([bank[r["clip_id"]] for r in rows], dtype=np.float64)
    else:
        pad = 0
        rows = sorted(hold, key=lambda r: r["clip_id"])
        seeds = np.asarray([[val.seed_for(root, r["clip_id"]) for root in val.ROOTS] for r in rows])
        baseline = cached_holdout(rows, seeds)
    return rows, seeds, baseline, pad


def collect(args):
    calibration = args.stage == "calibration"
    out = HERE / "calibration" if calibration else HERE / "validation" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    with (out / "writer.lock").open("a+b") as fp:
        if fp.seek(0, 2) == 0:
            fp.write(b"0")
            fp.flush()
        fp.seek(0)
        lock_writer(fp.fileno())
        run(args, out, calibration)


def run(args, out, calibration):
    start_time = time.monotonic()
    ev.weights("baseline")
    rows, seeds, baseline, pad = data(calibration)
    ids = np.asarray([r["clip_id"] for r in rows])
    sources = np.asarray([r["source_id"] for r in rows])
    assert seeds.shape == baseline.shape == (len(rows), 3)
    alpha_grid = GRID if calibration else (args.alpha,)
    ckpt = CURRENT if calibration else args.checkpoint.resolve()
    weights_hash = ev.digest(ckpt)
    config = dict(version=1, stage=args.stage, raw_checkpoint_sha256=weights_hash, alphas=list(alpha_grid),
                  batch=BATCH, protocol="july", codec=ev.july.CODEC, backbone=ev.BACKBONE,
                  manifest_sha256=ev.digest(ev.MANIFEST), prefix_padding=pad, shots=len(rows)-pad,
                  id_sha256=identifier(ids.tolist()), seeds_sha256=identifier(seeds.tolist()),
                  baseline_sha256=identifier(baseline.tolist()), per_shot_samples=3,
                  baseline_cost="training reference bank" if calibration else "published validation",
                  training_reference="DataDoP reconstructed trajectory", invalid_cost=6,
                  selection="maximum strict shot wins (three-seed average), then lower mean cost, then smaller alpha")
    stamp = out / "protocol.json"
    if stamp.exists() and read(stamp) != config:
        raise ValueError("Conflicting calibration/validation experiment in " + str(out))
    ev.save(stamp,config)
    tag = identifier(config)
    if (out / "summary.json").exists():
        done = read(out / "summary.json")
        if done["protocol_sha256"] != tag or ev.digest(out / "results.npz") != done["results_sha256"]:
            raise ValueError("Invalid completed experiment")
        print("Verified completed " + str(out), flush=True)
        return
    source = ev.july.load_adapter(ckpt).eval()
    mix_checkpoint = HERE / "mix/training/round2/models/adapter.pt"
    if ckpt == mix_checkpoint or ckpt == CURRENT or (CURRENT.is_file() and weights_hash == ev.digest(CURRENT)):
        training_dir = mix_checkpoint.parents[2] if ckpt == mix_checkpoint else PAIR / "training"
        complete = read(training_dir / "complete.json")
        half_path = training_dir / "models/half.pt"
        assert weights_hash == complete["full_sha256"] and ev.digest(half_path) == complete["half_sha256"]
        half = ev.july.load_adapter(half_path).state_dict()
        recalc = cl.scaled_adapter(source, 0.5).state_dict()
        assert all(torch.equal(half[k], recalc[k]) for k in half)
    adapters = {}
    for alpha in alpha_grid:
        adapter = cl.scaled_adapter(source, alpha)
        cl.check_scaling(source, adapter, alpha)
        adapters[alpha] = adapter.cuda()
    model = ev.july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    visual, truth = [], []
    for r in rows:
        key = r["clip_id"]
        with np.load(ev.DATA / "features" / (key + ".npz"), allow_pickle=False) as f:
            visual.append(f["visual"])
            truth.append(f["c2w"] if calibration else ev.reference(key)[::4])
    imgs = torch.from_numpy(np.stack(visual)).cuda()
    truth = np.stack(truth)
    costs = np.empty((len(alpha_grid),len(rows),3),np.float64)
    lengths = np.empty(costs.shape,np.int16)
    native = np.empty((*costs.shape,301),np.int16)
    if calibration:
        # Confirm bit-compatible sampler and evaluation cost against the archived
        # no-adapter behavior before borrowing all 10,524 baseline generations.
        row0 = rows[:BATCH]
        sampled = ev.july.rollout(model, [r["movement"] for r in row0], seeds[:BATCH,0].tolist(), "july")
        np.testing.assert_allclose([metric(s,t,True) for s,t in zip(sampled,truth[:BATCH])],
                                   baseline[:BATCH,0], rtol=0, atol=1e-10)
    progress_path = out / "progress.json"
    total = len(alpha_grid) * (len(rows)-pad) * 3
    done = 0
    for start in range(0,len(rows),BATCH):
        end = min(start+BATCH,len(rows))
        sl = slice(start,end)
        captions = [r["movement"] for r in rows[sl]]
        for j in range(3):
            for a, alpha in enumerate(alpha_grid):
                path = out / "batches" / f"alpha_{alpha:g}" / f"seed_{j}" / f"{start:06d}.npz"
                if not path.exists():
                    sequences = ev.july.rollout(model,captions,seeds[sl,j].tolist(),"july",adapters[alpha],imgs[sl])
                    packed = np.full((end-start,301),-1,np.int16)
                    size = np.asarray([len(s) for s in sequences],np.int16)
                    for b,s in enumerate(sequences):
                        packed[b,:len(s)] = s
                    batch_cost = [metric(s,t,calibration) for s,t in zip(sequences,truth[sl])]
                    cl.atomic_npz(path,tag=tag, ids=ids[sl],seeds=seeds[sl,j],
                                  costs=np.asarray(batch_cost),lengths=size,native=packed)
                with np.load(path,allow_pickle=False) as f:
                    if (str(f["tag"])!=tag or not np.array_equal(f["ids"],ids[sl])
                        or not np.array_equal(f["seeds"],seeds[sl,j])):
                        raise ValueError("Invalid cached trajectory batch " + str(path))
                    costs[a,sl,j],lengths[a,sl,j],native[a,sl,j] = f["costs"],f["lengths"],f["native"]
                done += end-max(pad,start)
        elapsed = time.monotonic()-start_time
        ev.save(progress_path,dict(stage=args.stage, done=done,total=total,
                                   shots=end-pad, total_shots=len(rows)-pad,elapsed_s=round(elapsed,1)))
        if start % (BATCH*8)==0 or end==len(rows):
            print(f"{args.stage} {done}/{total} generations ({elapsed:.1f}s)",flush=True)
    costs, lengths, native = costs[:,pad:], lengths[:,pad:], native[:,pad:]
    ids, seeds, sources, baseline = ids[pad:], seeds[pad:], sources[pad:], baseline[pad:]
    assert np.isfinite(costs).all() and np.all((lengths>0)&(lengths<=301))
    if not calibration and alpha_grid==(0.5,) and CURRENT.is_file() and weights_hash==ev.digest(CURRENT):
        expected = cached_holdout(rows,seeds,"paired")
        np.testing.assert_allclose(costs[0],expected,rtol=0,atol=1e-10)
    summary = dict(protocol_sha256=tag,shot_count=len(ids),seeds_per_shot=3,
                   baseline_mean=float(baseline.mean()), arms={})
    for a,alpha in enumerate(alpha_grid):
        wins = costs[a].mean(axis=1) < baseline.mean(axis=1)
        invalid = sum(
            ev.july.decode(sequence[:int(length)], "july")[0] is None
            for sequence,length in zip(native[a].reshape(-1,301),lengths[a].ravel())
        )
        summary["arms"][str(alpha)] = dict(alpha=alpha,shots_won=int(wins.sum()),shot_win_fraction=float(wins.mean()),
                mean_cost=float(costs[a].mean()),mean_cost_delta=float((costs[a]-baseline).mean()),
                single_draw_wins=int((costs[a]<baseline).sum()), single_draw_win_fraction=float((costs[a]<baseline).mean()),
                invalid=int(invalid))
    if calibration:
        ranking=sorted(summary["arms"].values(),key=lambda e:(-e["shots_won"],e["mean_cost"],e["alpha"]))
        summary["selected_alpha"]=ranking[0]["alpha"]
    cl.atomic_npz(out/"results.npz",ids=ids,sources=sources,seeds=seeds,baseline=baseline,
                  alphas=np.array(alpha_grid),costs=costs if calibration else costs[0],
                  lengths=lengths if calibration else lengths[0],native=native if calibration else native[0])
    summary["results_sha256"]=ev.digest(out/"results.npz")
    ev.save(out/"summary.json", summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="stage",required=True)
    commands.add_parser("calibration")
    validation=commands.add_parser("validation")
    validation.add_argument("--arm",required=True,choices=("current","mix","event"))
    validation.add_argument("--checkpoint",required=True,type=Path)
    validation.add_argument("--alpha",required=True,type=float,choices=GRID)
    inputs=parser.parse_args()
    if inputs.stage=="validation" and inputs.arm == "mix" and inputs.alpha != 0.5:
        parser.error("the historical mix deployment uses alpha = 0.5")
    if inputs.stage=="validation" and inputs.arm != "mix":
        selection = HERE / "calibration/summary.json"
        if not selection.is_file():
            selection = HERE / "comparison.json"
        if inputs.alpha != read(selection)["selected_alpha"]:
            raise ValueError("Held evaluation requires the strength chosen on feedback")
    collect(inputs)
