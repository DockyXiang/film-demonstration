"""Generate one complete pose after the same clip's reference or free-running history."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
ALIGNED = OUT.parent
sys.path.insert(0, str(ALIGNED / 'scripts'))
from evaluate_aligned import bin_scores, old, load_adapter

LENGTHS = (5, 15, 25)


def read_samples():
    with (OUT / 'per_clip.csv').open(encoding='utf-8-sig', newline='') as f:
        valid = defaultdict(set)
        for row in csv.DictReader(f):
            if row['status'] == 'valid':
                valid[row['method']].add(row['clip_id'])
    clips = sorted(valid['baseline'] & valid['meta'])
    assert len(clips) == 199
    samples = []
    for key in clips:
        gt = old.canonical(old.read_groundtruth(key), True)
        with np.load(ALIGNED / 'features' / (key + '.npz')) as feat:
            # Adapter caches expose q+3 classes; the frozen GenDoP consumes q.
            reference = feat['tokens'].reshape(30, 10).astype(np.int64) - 3
            np.testing.assert_array_equal(reference[0, :7], [256, 128, 128, 128, 128, 128, 128])
            assert reference.min() >= 0 and reference.max() <= 256
            np.testing.assert_allclose(feat['c2w'], gt, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(reference[:, 4:7] / 128. - 1., gt[:, :3, 3], atol=1/128. + 1e-6)
        with np.load(OUT / 'rollouts/meta' / (key + '.npz')) as data:
            sampled = data['native_ids'][:300].reshape(30, 10).astype(np.int64)
        prompt, visual = old.request_for(key, True)
        samples.append((key, prompt, visual, reference, sampled, gt))
    return samples


def next_pose(net, adapter, cond, images, prefix):
    core = net.mesh_decoder.model
    initial = torch.full_like(prefix[:, :1], net.opt.bos_token_id)
    embeds = torch.cat((cond, core.embd(torch.cat((initial, prefix), dim=1))), dim=1)
    result = core(inputs_embeds=embeds, use_cache=True)
    generated = []
    for channel in range(10):
        step = prefix.size(1) + channel
        hidden = result.last_hidden_state[:, -1:, :]
        logits = net.mesh_decoder.lm_head(hidden)[:, 0].float()
        with torch.autocast('cuda', enabled=False):
            delta = adapter(hidden.float(), images, torch.tensor([step], device='cuda'))[:, 0]
        scores = bin_scores(logits, step, 'july', delta)
        token = scores.argmax(1, keepdim=True)
        generated.append(token)
        if channel < 9:
            result = core(input_ids=token, past_key_values=result.past_key_values, use_cache=True)
    return torch.cat(generated, dim=1).cpu().numpy()


def measure(pose, gt):
    if (pose < 3).any() or (pose[7:9] <= 0).any():
        return None
    q = pose[:4] / 128.0 - 1.0
    if not np.any(q):
        return None
    rot = Rotation.from_quat(q[[1, 2, 3, 0]])
    angle = np.rad2deg((Rotation.from_matrix(gt[:3, :3]).inv() * rot).magnitude())
    distance = np.linalg.norm(pose[4:7] / 128.0 - 1.0 - gt[:3, 3])
    return float(angle), float(distance)


def summarize(rows):
    groups = {}
    for length in LENGTHS:
        subset = [r for r in rows if r['prefix_poses'] == length]
        pairs = [r for r in subset if r['true_angle_deg'] is not None and r['self_angle_deg'] is not None]
        group = {'attempted': len(subset), 'paired_valid': len(pairs)}
        for name in ['angle_deg', 'position']:
            true = np.array([r['true_' + name] for r in pairs])
            sampled = np.array([r['self_' + name] for r in pairs])
            group[name] = {'true': float(true.mean()), 'self': float(sampled.mean()),
                           'self_minus_true': float((sampled - true).mean()),
                           'true_lower': int((true < sampled).sum()), 'ties': int((true == sampled).sum())}
        groups[str(length + 1)] = group
    return groups


@torch.inference_mode()
def main():
    samples = read_samples()
    model = old.build_model(geometry_token_offset=0)
    adapter = load_adapter(ALIGNED / 'models/meta.pt').requires_grad_(False).eval().cuda()
    rows = []
    for i in range(0, len(samples), 2):
        chunk = samples[i:i + 2]
        images = torch.tensor(np.stack([c[2] for c in chunk]), device='cuda', dtype=torch.float32).repeat(2, 1)
        with torch.autocast('cuda', dtype=torch.float16):
            cond = model.encode_cond([c[1] for c in chunk])['cond_embeds'].repeat(2, 1, 1)
            for n in LENGTHS:
                prefixes = [c[field][:n].reshape(-1) for field in (3, 4) for c in chunk]
                out = next_pose(model, adapter, cond, images, torch.tensor(np.stack(prefixes), device='cuda'))
                for j, c in enumerate(chunk):
                    row = {'clip_id': c[0], 'prefix_poses': n, 'target_pose': n + 1}
                    for name, predicted in zip(('true', 'self'), (out[j], out[j + len(chunk)])):
                        angle, distance = measure(predicted, c[5][n]) or (None, None)
                        row[name + '_angle_deg'] = angle
                        row[name + '_position'] = distance
                        row[name + '_ids'] = ' '.join(map(str, predicted))
                    rows.append(row)
        if i % 40 == 0:
            print('clips', i + len(chunk), '/', len(samples), flush=True)
    with (OUT / 'pose_prefix_probe.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'model': 'aligned meta', 'clips': len(samples),
        'next_pose_policy': 'ten autoregressive greedy tokens, identical July mask and adapter rows in both branches',
        'history': 'quantized GT or original sampled meta native IDs; prefix ends after 5, 15, or 25 complete poses',
        'geometry': 'native bins decoded in the common first-camera training coordinates. Ground truth uses original continuous poses, inverse first camera and translation divided by max displacement plus 1e-5. No prefix-end alignment or rescaling. SO(3) geodesic angle in degrees and Euclidean distance.',
        'by_target_pose': summarize(rows),
    }
    old.save_json(OUT / 'pose_prefix_probe.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
