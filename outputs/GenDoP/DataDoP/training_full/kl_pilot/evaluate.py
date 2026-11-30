"""Paired development evaluation on the fixed 256-source-held shot subset."""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

from study import ROOT, splits

sys.path.insert(0, str(ROOT.parent / 'paired_win'))
import validate_pair as val
import closedloop as cl

ev = val.ev
ARMS = ('K0', 'K1', 'K2')
OUT = ROOT / 'evaluation'
TOLERANCES = dict(f1=0.005, coverage=0.005, clatr_clip=0.5, clatr_fid_relative=0.05)


def dev_rows():
    all_a, _, fit, dev = splits()
    rows = sorted(dev, key=lambda row: row['clip_id'])
    excluded = {r['source_id'] for r in (*all_a, *fit)}
    if (len(rows) != 256 or len({r['clip_id'] for r in rows}) != 256 or
            any(r['split'] != 'B' or r['source_id'] in excluded for r in rows)):
        raise ValueError('Development cohort overlaps training or does not match the pilot size')
    return rows


def collect(arm, rows):
    directory = OUT / arm
    ids = np.asarray([r['clip_id'] for r in rows])
    sources = np.asarray([r['source_id'] for r in rows])
    seeds = np.asarray([[val.seed_for(root, key) for root in val.ROOTS] for key in ids], dtype=np.int64)
    adapter_path = ROOT / arm / 'round2/models/adapter.pt'
    weight = ev.weights('baseline')[1] if arm == 'baseline' else ev.digest(adapter_path)
    contract = dict(version=1, arm=arm, raw_weight=weight, backbone=ev.BACKBONE, cohort=val.hash_json(rows),
                    roots=list(val.ROOTS), batch=val.BATCH, codec=ev.july.CODEC, protocol='july',
                    residual_strength=0 if arm == 'baseline' else 0.5, invalid_cost=6)
    stamp = directory / 'protocol.json'
    if stamp.exists() and val.read(stamp) != contract:
        raise ValueError(f'Development cache protocol mismatch for {arm}')
    ev.save(stamp, contract)
    tag = val.hash_json(contract)
    target, marker = directory / 'rollouts.npz', directory / 'rollouts.json'
    if marker.exists():
        if val.read(marker) != dict(tag=tag, sha256=ev.digest(target)):
            raise ValueError(f'Invalid development rollout archive for {arm}')
        return target

    adapter, model = None, None
    if arm != 'baseline':
        raw = ev.july.load_adapter(adapter_path).eval()
        scaled = cl.scaled_adapter(raw, 0.5)
        cl.check_scaling(raw, scaled, 0.5)
        adapter = scaled.cuda()
    shape = (len(rows), len(val.ROOTS))
    costs = np.zeros(shape, dtype=np.float64)
    poses_errors = np.full(shape + (2,), np.nan, dtype=np.float64)
    lengths = np.zeros(shape, dtype=np.int16)
    native = np.full(shape + (301,), -1, dtype=np.int16)
    begun = time.monotonic()
    for start in range(0, len(rows), val.BATCH):
        sl = slice(start, min(start + val.BATCH, len(rows)))
        group = rows[sl]
        truth = [ev.reference(key)[::4] for key in ids[sl]]
        visual = None
        for j, root in enumerate(val.ROOTS):
            path = directory / 'batches' / str(root) / f'{start:06d}.npz'
            if not path.exists():
                if model is None:
                    model = ev.july.old.build_model(geometry_token_offset=0)
                    assert not any(p.requires_grad for p in model.parameters())
                if adapter is not None and visual is None:
                    images = []
                    for key in ids[sl]:
                        with np.load(ev.DATA / 'features' / (key + '.npz'), allow_pickle=False) as f:
                            images.append(f['visual'])
                    visual = torch.from_numpy(np.stack(images)).cuda()
                sequences = ev.july.rollout(model, [r['movement'] for r in group], seeds[sl, j].tolist(),
                                             'july', adapter, visual)
                for i, (seq, gt) in enumerate(zip(sequences, truth, strict=True), start):
                    pose, _ = ev.july.decode(seq, 'july')
                    lengths[i, j] = len(seq)
                    native[i, j, :len(seq)] = seq
                    if pose is None:
                        costs[i, j] = 6.
                    else:
                        metric = ev.july.old.geometry_metrics(pose, gt)
                        pos, rot = metric['position_ade'], metric['rotation_deg']
                        poses_errors[i, j] = (pos, rot)
                        costs[i, j] = pos + rot / 180
                cl.atomic_npz(path, tag=tag, ids=ids[sl], seeds=seeds[sl, j], costs=costs[sl, j],
                              pose_errors=poses_errors[sl, j], lengths=lengths[sl, j], native=native[sl, j])
            else:
                with np.load(path, allow_pickle=False) as f:
                    if (str(f['tag']) != tag or not np.array_equal(f['ids'], ids[sl]) or
                            not np.array_equal(f['seeds'], seeds[sl, j])):
                        raise ValueError(f'Generation batch belongs to a different cohort or seed at {path}')
                    costs[sl, j], poses_errors[sl, j] = f['costs'], f['pose_errors']
                    lengths[sl, j], native[sl, j] = f['lengths'], f['native']
        visited = sl.stop * len(val.ROOTS)
        ev.save(directory / 'progress.json', dict(stage='generation', arm=arm, done=visited, total=seeds.size,
                                                 elapsed_s=round(time.monotonic() - begun, 1)))
        if start % 64 == 0 or sl.stop == len(rows):
            print(f'Dev {arm} {visited}/{seeds.size} trajectories', flush=True)
    if not (np.isfinite(costs).all() and ((lengths >= 1) & (lengths <= 301)).all()):
        raise ValueError(f'Invalid geometric results for {arm}')
    cl.atomic_npz(target, ids=ids, sources=sources, seeds=seeds, costs=costs,
                  pose_errors=poses_errors, lengths=lengths, native=native)
    ev.save(marker, dict(tag=tag, sha256=ev.digest(target)))
    return target


def paper_scores(rows, specifications, output, eligible=None):
    from metric_full import encode_set, enc

    decoded, fingerprints = {}, {}
    for label, (file, draw) in specifications.items():
        with np.load(file, allow_pickle=False) as samples:
            assert samples['ids'].tolist() == [r['clip_id'] for r in rows]
            decoded[label] = {key: ev.july.decode(seq[:size], 'july') for key, seq, size in zip(
                samples['ids'], samples['native'][:, draw], samples['lengths'][:, draw], strict=True)}
        fingerprints[label] = ev.digest(file)
    status = {r['clip_id']: {label: poses[r['clip_id']][1] for label, poses in decoded.items()} for r in rows}
    supported = {'valid', 'early_eos_or_wrong_length'}
    keep = [r for r in rows if set(status[r['clip_id']].values()) <= supported and
            (eligible is None or r['clip_id'] in eligible)]
    if len(keep) < 20:
        raise ValueError('Too few jointly scorable shots for five official coverage folds')

    def prediction(label, key, fingerprint):
        assert fingerprint == fingerprints[label]
        return decoded[label][key]

    methods, fallbacks = encode_set(keep, fingerprints, status, prediction, ev.reference, output)
    return dict(methods=methods, fallback_counts=fallbacks, shot_ids=[r['clip_id'] for r in keep],
                excluded_statuses={key: reasons for key, reasons in status.items() if not set(reasons.values()) <= supported},
                evaluator_seed=enc.RNG_SEED, evaluator_sha256=enc.HASH)


def prepare_baseline():
    rows = dev_rows()
    target = collect('baseline', rows)
    path = OUT / 'baseline' / 'summary.json'
    contract = dict(roots=list(val.ROOTS), generation_sha256=ev.digest(target),
                    tolerances_vs_original=TOLERANCES, cohort_digest=val.hash_json(rows))
    if path.exists():
        summary = val.read(path)
        if summary['contract'] != contract:
            raise ValueError('Saved baseline/evaluation bounds do not match the current cohort')
        return summary
    gc.collect()
    torch.cuda.empty_cache()
    specs = {f'seed_{j}': (target, j) for j in range(3)}
    paper = paper_scores(rows, specs, path.parent)
    with np.load(target, allow_pickle=False) as f:
        base_mean = float(f['costs'].mean())
        invalid = int(np.isnan(f['pose_errors'][..., 0]).sum())
    summary = dict(contract=contract, paper=paper, baseline_mean=base_mean, invalid=invalid,
                   tolerance_origin='Prespecified metric_tolerances_vs_baseline from the preceding pilot protocol')
    ev.save(path, summary)
    print('Frozen baseline metric tolerances', TOLERANCES, 'GenDoP mean cost', base_mean, flush=True)
    return summary


def paired_intervals(cost, control, original, sources):
    _, ix = np.unique(sources, return_inverse=True)
    n = np.bincount(ix)
    draw = np.random.default_rng(val.BOOT_SEED).integers(len(n), size=(val.BOOT, len(n)))
    size = n[draw].sum(axis=1)

    def interval(x):
        totals = np.bincount(ix, weights=x)
        return dict(mean=float(x.mean()), ci95=np.quantile(totals[draw].sum(axis=1) / size, [.025, .975]).tolist())

    return dict(win_gain=interval((cost < original).astype(float) - (control < original).astype(float)),
                mean_cost_delta=interval(cost - control))


def run(arm):
    if arm not in ARMS:
        raise ValueError(f'Unknown pilot arm {arm}')
    baseline = prepare_baseline()
    rows = dev_rows()
    base_file = OUT / 'baseline' / 'rollouts.npz'
    target = collect(arm, rows)
    path = target.parent / 'summary.json'
    contract = dict(arm=arm, generation_sha256=ev.digest(target), baseline_sha256=ev.digest(base_file),
                    baseline_summary_sha256=ev.digest(base_file.parent / 'summary.json'),
                    comparison_sha256={a: ev.digest(OUT / a / 'rollouts.npz') for a in ARMS[:ARMS.index(arm)]
                                       if (OUT / a / 'rollouts.json').exists()})
    if path.exists() and val.read(path)['contract'] == contract:
        return val.read(path)
    gc.collect()
    torch.cuda.empty_cache()
    paper = paper_scores(rows, {'baseline': (base_file, 0), arm: (target, 0)}, path.parent,
                         eligible=set(baseline['paper']['shot_ids']))
    original, current = paper['methods']['baseline'], paper['methods'][arm]
    gates = {key: current[key] >= original[key] - TOLERANCES[key] for key in ('f1', 'coverage', 'clatr_clip')}
    gates['clatr_fid'] = current['clatr_fid'] <= original['clatr_fid'] * (1 + TOLERANCES['clatr_fid_relative'])
    with np.load(target, allow_pickle=False) as new, np.load(base_file, allow_pickle=False) as old:
        for field in ('ids', 'seeds', 'sources'):
            np.testing.assert_array_equal(new[field], old[field])
        cost, ref = new['costs'].mean(1), old['costs'].mean(1)
        errors, sources = new['pose_errors'], new['sources']
        valid = np.isfinite(errors[..., 0])
        position, rotation = errors[valid].mean(0).tolist() if valid.any() else (None, None)
        comparisons = {'baseline': paired_intervals(cost, ref, ref, sources)}
        for other in contract['comparison_sha256']:
            with np.load(OUT / other / 'rollouts.npz', allow_pickle=False) as f:
                for field in ('ids', 'seeds', 'sources'):
                    np.testing.assert_array_equal(new[field], f[field])
                comparisons[other] = paired_intervals(cost, f['costs'].mean(1), ref, sources)
    summary = dict(contract=contract, shots=len(cost), sources=len(set(sources)), seeds_per_shot=3,
                   shots_won=int((cost < ref).sum()), ties=int((cost == ref).sum()),
                   shot_win_fraction=float((cost < ref).mean()), mean_cost=float(cost.mean()),
                   baseline_mean_cost=float(ref.mean()), comparisons=comparisons, invalid=int((~valid).sum()),
                   mean_position_ade_valid=position, mean_rotation_deg_valid=rotation,
                   paper_root=val.ROOTS[0], paper=paper, metric_tolerance_pass=gates,
                   all_four_in_tolerance=all(gates.values()))
    ev.save(path, summary)
    print(f'{arm}: {summary["shots_won"]}/{len(cost)} shots won, mean {summary["mean_cost"]:.6f}, four {gates}', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('baseline', *ARMS))
    arm = parser.parse_args().arm
    prepare_baseline() if arm == 'baseline' else run(arm)
