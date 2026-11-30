"""Check which phase the adapter uses on stored, source-separated feedback prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
FOLLOW = HERE.parent
FULL = FOLLOW.parent
sys.path[:0] = [str(FOLLOW), str(FULL / "paired_win")]
from pair_data import partition


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def event_labels(steps, floors):
    # Same normalization and smoothing as the A cache with its two frozen floors.
    groups = steps.reshape(-1, 29, 2, 3)
    speed = np.linalg.norm(groups, axis=-1)
    scale = np.maximum(np.percentile(speed, 85, axis=1), floors)[:, None, :]
    scaled = (groups / np.maximum(scale, speed / 2.0)[..., None]).reshape(steps.shape).astype(np.float32)
    pad = np.pad(scaled, ((0, 0), (1, 1), (0, 0)), mode="edge")
    smooth = np.ascontiguousarray(0.25 * pad[:, :-2] + 0.5 * pad[:, 1:-1] + 0.25 * pad[:, 2:])
    # Vectorized equivalent of query_cuts from prepare_event_targets.
    prefix = np.pad(smooth.astype(np.float64).cumsum(1), ((0,0),(1,0),(0,0)))
    candidates = np.asarray([(a,b) for a in range(3,24) for b in range(a+3,27)])
    a, b = candidates.T
    between = ((prefix[:,a]**2).sum(-1)/a + ((prefix[:,b]-prefix[:,a])**2).sum(-1)/(b-a)
               + ((prefix[:,-1:]-prefix[:,b])**2).sum(-1)/(29-b))
    cuts = candidates[(between - .002*((a-10)**2+(b-20)**2)).argmax(1)]
    return cuts_to_tokens(cuts)


def cuts_to_tokens(cuts):
    pos = np.minimum(np.arange(300) // 10, 28)
    return (pos >= cuts[:, 0, None]).astype(np.int8) + (pos >= cuts[:, 1, None])


def local_motion(poses):
    poses = np.linalg.inv(poses[0]) @ poses
    poses[:, :3, 3] /= np.linalg.norm(poses[:, :3, 3], axis=1).max() + 1e-5
    delta = np.linalg.inv(poses[:-1]) @ poses[1:]
    return np.column_stack((delta[:, :3, 3], Rotation.from_matrix(delta[:, :3, :3]).as_rotvec())).astype(np.float32)


def score(target, probabilities):
    labels = probabilities.argmax(axis=-1)
    confusion = np.bincount((3 * target + labels).flatten(), minlength=9).reshape(3, 3)
    # Exact expected agreement when every reference gets a different shot's
    # predictions at the same token positions (all ordered pairs of shots).
    n, length = target.shape
    correct = (target == labels).sum()
    all_pair_correct = sum(np.dot((target == c).sum(0), (labels == c).sum(0)) for c in range(3))
    other_shot_accuracy = float((all_pair_correct - correct) / (n*(n-1)*length))
    accuracy = float(correct / (n*length))
    recall = np.diag(confusion) / confusion.sum(1)
    f1 = 2 * np.diag(confusion) / (confusion.sum(0) + confusion.sum(1))
    # Decode one increasing sequence from per-token probabilities only for reporting cut error.
    p = probabilities.clip(1e-8, 1)
    cumsum = np.pad(np.log(p).reshape(-1, 30, 10, 3).sum(2).cumsum(1), ((0,0),(1,0),(0,0)))
    candidates = np.asarray([(a, b) for a in range(3, 24) for b in range(a+3, 27)])
    a, b = candidates.T
    logp = (cumsum[:,a,0] + cumsum[:,b,1] - cumsum[:,a,1] + cumsum[:,-1:,2] - cumsum[:,b,2])
    cuts = candidates[logp.argmax(1)]
    actual = np.stack([(target[:,::10]==0).sum(1), (target[:,::10]!=2).sum(1)], axis=1)
    return dict(shots=len(target), token_accuracy=accuracy,
                time_matched_other_shot_accuracy=other_shot_accuracy,
                same_shot_accuracy_gain=accuracy-other_shot_accuracy,
                macro_f1=float(f1.mean()), class_recall=recall.tolist(),
                accuracy_by_fixed_third=(labels==target).reshape(-1,3,100).mean((0,2)).tolist(),
                boundary_mae_in_pose_steps=np.abs(cuts-actual).mean(0).tolist())


def accuracy_difference(target, learned, fixed, source_ids):
    by_shot = ((learned.argmax(-1)==target).mean(1) - (fixed.argmax(-1)==target).mean(1))
    names, codes = np.unique(source_ids,return_inverse=True)
    counts = np.bincount(codes)
    sums = np.bincount(codes,weights=by_shot)
    sample = np.random.default_rng(240116).integers(0,len(names),size=(4000,len(names)))
    interval = np.percentile(sums[sample].sum(1)/counts[sample].sum(1),[2.5,97.5])
    return dict(mean=float(by_shot.mean()),source_bootstrap_95=interval.tolist(),sources=len(names))


def inputs():
    sys.path.insert(0, str(FULL.parent.parent / "pilot1200/aligned/scripts"))
    from evaluate_aligned import decode
    a, b, held = partition()
    cohort = FOLLOW / "paired3_pilot/cohort.json"
    c = read(cohort)
    keys = c["B_select"]
    by_id = {r["clip_id"]: r for r in b}
    src = {by_id[k]["source_id"] for k in keys}
    assert len(keys)==len(set(keys))==256 and len(src)==103
    assert src.isdisjoint(by_id[k]["source_id"] for k in c["B_meta"])
    assert src.isdisjoint(r["source_id"] for r in a+held)
    meta = read(FOLLOW / "event_targets/ready.json")
    assert digest(FULL / "data/manifest.csv")==meta["manifest_sha256"]
    assert meta["minimum_window"] == 3 and meta["window_prior"] == .002
    full_labels = np.load(FOLLOW / "event_targets/phases.npy", mmap_mode="r")
    lookup = {r["clip_id"]:i for i,r in enumerate(a)}
    a_labels = full_labels[[lookup[k] for k in c["A"]]]
    medians = np.median(np.stack([(a_labels[:,::10]==0).sum(1),(a_labels[:,::10]!=2).sum(1)],1), axis=0)
    floors = np.asarray(meta["group_speed_floors"])
    # Verify the independent application of the A fit cut procedure before scoring B.
    with_checked = []
    for k in c["A"][:16]:
        with np.load(FULL.parent / "features" / (k+".npz"), allow_pickle=False) as d:
            with_checked.append(d["steps"])
    np.testing.assert_array_equal(event_labels(np.stack(with_checked), floors), a_labels[:16])
    old = FOLLOW / "event/training/round2"
    expected = read(old / "training.json")["inputs"]["adapter"]
    true_h, free_h, visuals, steps, gen_steps, valid = [], [], [], [], [], []
    for i,key in enumerate(keys):
        with (np.load(FULL.parent/"features"/(key+".npz"), allow_pickle=False) as t,
              np.load(old/"B"/(key+".npz"), allow_pickle=False) as g):
            assert str(g["clip_id"])==key and int(g["round"])==2 and str(g["checkpoint_sha256"])==expected
            np.testing.assert_array_equal(g["visual"], t["visual"])
            true_h.append(t["h"])
            free_h.append(g["h"])
            visuals.append(t["visual"])
            steps.append(t["steps"])
            pose,_ = decode(g["native_ids"][:int(g["length"])], "july")
            if pose is not None:
                valid.append(i)
                gen_steps.append(local_motion(pose))
    return (dict(sample_split="B_select", shots=len(keys), sources=len(src), cohort_sha256=digest(cohort),
                 phase_labels_definition="Three ordered low within-segment 6D motion-variation windows; A-fitted normalization floors",
                 free_prefix_provenance="archive of old event round2 behavior rollouts, sampled by its input round1 raw weights at strength 1",
                 free_prefix_checkpoint=expected, valid_archive_rollouts=len(valid), checked_A_label_rows=16,
                 A_subset_time_median_cuts=medians.tolist(), floors_A=floors.tolist()),
            medians, event_labels(np.stack(steps),floors), event_labels(np.stack(gen_steps),floors),
            np.asarray(valid), np.stack(visuals), np.stack(true_h), np.stack(free_h), np.asarray([by_id[k]["source_id"] for k in keys]))


@torch.inference_mode()
def predict(model, h, visual):
    pos = torch.arange(300)
    model.eval()
    probabilities = []
    for i in range(0,len(h),8):
        probs = model.phase_probabilities(torch.from_numpy(h[i:i+8]), torch.from_numpy(visual[i:i+8]), pos)
        probabilities.append(probs.cpu().numpy())
    return np.concatenate(probabilities)


def score_current_rollouts():
    """Read the recorded, same-forward-pass probabilities from the current model."""
    sys.path.insert(0, str(FULL.parent.parent / "pilot1200/aligned/scripts"))
    from evaluate_aligned import decode
    a,b,held = partition()
    cohort = read(FOLLOW / "paired3_pilot/cohort.json")
    ids = sorted(cohort["B_select"])
    by_id = {row["clip_id"]: row for row in b}
    sources = {by_id[k]["source_id"] for k in ids}
    assert len(ids)==len(set(ids))==256 and len(sources)==103
    assert sources.isdisjoint(by_id[k]["source_id"] for k in cohort["B_meta"])
    assert sources.isdisjoint(r["source_id"] for r in a+held)
    baselines = read(HERE/"phase_baselines.json")["protocol"]
    floors = np.asarray(baselines["floors_A"])
    assert baselines["cohort_sha256"] == digest(FOLLOW/"paired3_pilot/cohort.json")
    current_hash = digest(HERE/"learned/adapter.pt")
    seen, valid_keys, invalid, targets, generated, routed = [], [], [], [], [], []
    tags = set()
    for f in sorted((HERE/"rollouts/learned/draw0").glob("*.npz")):
        baseline_path = FOLLOW/"paired3_pilot/feedback/baseline/draw0"/f.name
        with np.load(f,allow_pickle=False) as x, np.load(baseline_path,allow_pickle=False) as baseline:
            assert str(x["checkpoint"]) == current_hash
            np.testing.assert_array_equal(x["ids"],baseline["ids"])
            np.testing.assert_array_equal(x["seeds"],baseline["seeds"])
            keys = x["ids"].tolist()
            assert ids[len(seen):len(seen)+len(keys)]==keys
            seen.extend(keys)
            tags.add(str(x["tag"]))
            probs = x["phase_probs"].astype(np.float32)
            assert len(probs.shape)==3 and probs.shape[0]==len(keys) and probs.shape[2]==3
            for k,native,n,raw in zip(keys,x["native"],x["lengths"],probs, strict=True):
                poses,status = decode(native[:int(n)], "july")
                if poses is None:
                    invalid.append({"id":k,"reason":status})
                    continue
                prob = raw[:300]
                assert prob.shape==(300,3) and np.isfinite(prob).all() and prob.min()>=0
                np.testing.assert_allclose(prob.sum(axis=-1),1,atol=.001,rtol=0)
                with np.load(FULL.parent/"features"/(k+".npz"),allow_pickle=False) as t:
                    targets.append(t["steps"])
                valid_keys.append(k)
                generated.append(local_motion(poses))
                routed.append(prob)
    if seen != ids:
        raise ValueError(f"Waiting for all B_select shots: found {len(seen)} of {len(ids)}")
    assert len(tags)==1 and routed
    truth = event_labels(np.stack(targets),floors)
    gen = event_labels(np.stack(generated),floors)
    predictions = {"learned":np.stack(routed)}
    for name,cut in (("fixed_10_20",[10,20]),("train_A_median",baselines["A_subset_time_median_cuts"])):
        predictions[name] = np.eye(3)[cuts_to_tokens(np.broadcast_to(cut,(len(routed),2)))]
    values = {name: dict(vs_reference=score(truth,v),vs_generated=score(gen,v)) for name,v in predictions.items()}
    paired = {name:accuracy_difference(y,predictions["learned"],predictions["fixed_10_20"],[by_id[k]["source_id"] for k in valid_keys])
              for name,y in (("vs_reference",truth),("vs_generated",gen))}
    protocol = dict(split="B_select", requested_shots=len(seen), sources=len(sources), valid_shots=len(routed),
                    excluded=invalid, checkpoint_sha256=current_hash, cohort_sha256=baselines["cohort_sha256"],
                    rollout_tag=tags.pop(), inputs="learned arm at strength 0.5, logged during generation, draw 0",
                    targets="A-fitted event segmentation applied separately to reference and sampled path",
                    control="every routing method is scored on the identical current learned-arm paths and references",
                    selection="complete decodable draw-0 samples", unit="one hard phase label per GenDoP token")
    out = HERE/"phase_metrics_current_rollouts.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(protocol=protocol,methods=values,learned_minus_fixed_accuracy=paired),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(out)
    print(out)


def main(baselines_only):
    torch.set_num_threads(2)
    protocol, median, truth, gen, valid, visuals, teacher_h, free_h, source_ids = inputs()
    predictions = {}
    for name, cut in (("fixed_10_20", [10,20]), ("train_A_median", median)):
        labels = cuts_to_tokens(np.broadcast_to(cut, (len(truth),2)))
        probabilities = np.eye(3)[labels]
        predictions[name] = (probabilities, probabilities)
    if not baselines_only:
        from phase_adapter import load_phase_adapter
        file = HERE/"learned/adapter.pt"
        model = load_phase_adapter(file)
        protocol["learned_checkpoint_sha256"] = digest(file)
        predictions["learned"] = predict(model,teacher_h,visuals), predict(model,free_h,visuals)
    values = {}
    for name, (teacher, free) in predictions.items():
        values[name] = dict(teacher_prefix_vs_reference=score(truth,teacher),
                            archived_free_prefix_vs_reference=score(truth[valid],free[valid]),
                            archived_free_prefix_vs_generated=score(gen,free[valid]))
    paired = {}
    if not baselines_only:
        l_teacher,l_free = predictions["learned"]
        fixed = predictions["fixed_10_20"][0]
        paired = dict(teacher_prefix_vs_reference=accuracy_difference(truth,l_teacher,fixed,source_ids),
                      archived_free_prefix_vs_reference=accuracy_difference(truth[valid],l_free[valid],fixed[valid],source_ids[valid]),
                      archived_free_prefix_vs_generated=accuracy_difference(gen,l_free[valid],fixed[valid],source_ids[valid]))
    out = HERE / ("phase_baselines.json" if baselines_only else "phase_metrics.json")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(protocol=protocol, methods=values,learned_minus_fixed_accuracy=paired),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(out)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baselines-only", action="store_true")
    mode.add_argument("--current-rollouts",action="store_true")
    args = parser.parse_args()
    if args.current_rollouts:
        score_current_rollouts()
    else:
        main(args.baselines_only)
