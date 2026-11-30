"""Train DGCA with query angular amplitude and agreement-weighted demonstration axes."""
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[4]))
from writer_lock import lock_writer

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from train_variant import DemonstrationTargets, FULL, pair_data, train_pair, warmup

EPS = 1e-8  # radians per 30-pose increment


def anchor_steps(raw):
    """Return the real per-step local axis and angle, including stops and tiny turns."""
    speed = np.linalg.norm(raw, axis=-1)
    moving = speed > 0
    axes = np.divide(raw, speed[..., None], out=np.zeros_like(raw), where=moving[..., None])
    return np.concatenate((axes, speed[..., None]), axis=-1)


def rotate(own, turn, summed_lengths):
    """Fuse demo and true local axes in radians, with exact zero on stopped steps."""
    axis, amplitude = own[..., :3], own[..., 3:]
    length = torch.linalg.vector_norm(turn, dim=-1, keepdim=True)
    demo_axis = turn / length.clamp_min(EPS)
    agreement = (length / summed_lengths.clamp_min(EPS)).clamp(max=1)
    same_direction = (axis * demo_axis).sum(-1, keepdim=True).clamp(0, 1)
    trust = agreement * same_direction
    combined = (1 - trust) * axis + trust * demo_axis
    return amplitude * combined / torch.linalg.vector_norm(combined, dim=-1, keepdim=True).clamp_min(EPS)


class RotationAnchors(DemonstrationTargets):
    def __init__(self, rows):
        super().__init__("event")
        self.signature.update(variant="rotation_anchor",
                              anchor_code_sha256=warmup.sha(Path(__file__)),
                              angular_epsilon_rad=EPS,
                              amplitude="A true local angle at each step, preserving within-phase pace and stops",
                              axis="aligned demo coherence times positive cosine to A local step axis")

        def load_steps(row):
            with np.load(FULL.parent / "features" / (row["clip_id"] + ".npz")) as data:
                return data["steps"]

        with ThreadPoolExecutor(max_workers=5) as workers:
            raw = np.stack(list(workers.map(load_steps, rows)))
        expected = warmup.read_json(self.cache / "ready.json")["raw_steps_sha256"]
        assert hashlib.sha256(raw.tobytes()).hexdigest() == expected
        assert raw.shape == (19314, 29, 6) and np.isfinite(raw).all()
        self.anchors = anchor_steps(raw[..., 3:])
        self.signature["raw_steps_sha256"] = expected
        self.signature["anchor_sha256"] = hashlib.sha256(self.anchors.tobytes()).hexdigest()

    def bind(self, mean, std, device):
        raw = torch.from_numpy(np.load(self.cache / "target_candidates.npy")).to(device)
        phase = torch.from_numpy(np.load(self.cache / "phases.npy")[:, :290:10].copy()).to(device).long()
        step = (torch.arange(300, device=device) // 10).clamp_max(28)
        mean, std = mean.to(device), std.to(device)
        standardized = (raw - mean) / std
        rotations = raw[..., 3:].contiguous()
        lengths = torch.linalg.vector_norm(rotations, dim=-1, keepdim=True)
        own = torch.from_numpy(self.anchors).to(device)

        def target_for(ids, neighbors, weights, canonical_motions, fixed_phase):
            mixed = (0.75 * weights + 0.25 / weights.shape[1])[..., None, None]
            phases = phase[ids]
            # Match the prior target's arithmetic order for all translation columns.
            translation = (mixed * standardized[ids]).sum(1)[..., :3]
            indices = phases[..., None].expand(-1, -1, 3)
            demo_turn = (mixed * rotations[ids]).sum(1).gather(1, indices)
            demo_size = (mixed * lengths[ids]).sum(1).gather(1, phases[..., None])
            angular = rotate(own[ids], demo_turn, demo_size)
            angular = (angular - mean[0, phases, 3:]) / std[0, phases, 3:]
            target = torch.cat((translation.gather(1, indices), angular), dim=-1)
            return target[:, step]

        return target_for


def check(targets):
    # Exact cancellation, aligned and opposed demos, a stopped step, and a reversal.
    own = torch.tensor([[1., 0, 0, .4], [1., 0, 0, .4], [1., 0, 0, .4],
                        [0., 0, 0, 0], [-1., 0, 0, .4]])
    raw_turn = torch.tensor([[0., 0, 0], [2., 0, 0], [-2., 0, 0],
                             [2., 0, 0], [2., 0, 0]])
    result = rotate(own, raw_turn, torch.full((5, 1), 2.))
    torch.testing.assert_close(result, own[:, :3] * own[:, 3:])
    pauses = np.array([[[.2,0,0], [1e-10,0,0], [0,0,0], [-.3,0,0]]], dtype=np.float32)
    tiny = torch.from_numpy(anchor_steps(pauses))
    result = rotate(tiny, torch.tensor([1.,0.,0.]).expand(1,4,3), torch.ones(1,4,1))
    torch.testing.assert_close(result, torch.from_numpy(pauses), rtol=1e-6, atol=1e-14)
    phase = np.load(targets.cache / "phases.npy")
    ids = torch.tensor([5, 10, 51, 675, 13211])
    a, _, _ = pair_data.partition()
    global_indices = np.array([int(r["global_index"]) for r in a])
    motions = torch.from_numpy(np.load(warmup.RANK / "motion_phase.npy")[global_indices])
    mean, std = motions.mean(0, keepdim=True), motions.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    old = DemonstrationTargets("event").bind(mean, std, "cpu")
    new = targets.bind(mean, std, "cpu")
    logits = torch.randn((len(ids), 32), generator=torch.Generator().manual_seed(28)).requires_grad_()
    weights = logits.softmax(-1)
    args = (ids, None, weights, None, None)
    previous, current = old(*args), new(*args)
    torch.testing.assert_close(current[..., :3], previous[..., :3], rtol=0, atol=0)
    segment = torch.from_numpy(phase[ids]).long()
    angular = current[..., 3:] * std[0, segment, 3:] + mean[0, segment, 3:]
    physical_size = torch.linalg.vector_norm(angular, dim=-1)
    steps = (torch.arange(300) // 10).clamp_max(28)
    expected = torch.from_numpy(targets.anchors)[ids][:, steps, 3]
    torch.testing.assert_close(physical_size, expected, rtol=1e-5, atol=1e-7)
    # A direction-sensitive probe must keep the rotation route to the selector.
    sensitivity = torch.autograd.grad(current[..., 3].mean(), logits)[0]
    assert torch.isfinite(sensitivity).all() and sensitivity.norm().item() > 0
    return dict(split="A", calibration="real training mean/std", tested_ids=ids.tolist(),
                translation_bitwise_equal=True, physical_max_angle_error=float((expected-physical_size).abs().max()),
                rotation_only_selector_logit_gradient_norm=float(sensitivity.norm()),
                static_aligned_cancelled_opposed_and_reversal=True)


def train():
    a, feedback, held = pair_data.partition()
    assert (len(a), len(feedback), len(held)) == (19314,3508,1321)
    targets = RotationAnchors(a)
    torch.set_num_threads(2)
    check_result = check(targets)
    train_pair.cl.write_json(OUT / "target_checks.json", check_result)
    ids = np.array([int(r["index"]) for r in feedback], dtype="<i8")
    protocol = dict(demo_targets=targets.signature, counts=dict(train=len(a),feedback=len(feedback),validation=len(held)),
                    manifest_sha256=pair_data.SPLIT_SHA, feedback_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                    warmup_epochs=warmup.dgca.EPOCHS, sampled_rounds=2,
                    evaluation_strength=0.5, references_sha256=warmup.sha(FULL / "data/train_references.npy"))
    if (OUT / "protocol.json").exists() and warmup.read_json(OUT / "protocol.json") != protocol:
        raise ValueError("Existing rotation-anchor experiment uses a different protocol")
    train_pair.cl.write_json(OUT / "protocol.json", protocol)
    print("Target checks passed", check_result, flush=True)
    warmup.fit("selector", feedback_global_ids=ids, output_dir=OUT / "warmup", demo_targets=targets)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    train_pair.run(experiment_dir=OUT, demo_targets=targets)


if __name__ == "__main__":
    with (OUT / "train.lock").open("a+b") as lock:
        if lock.seek(0, 2) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        lock_writer(lock.fileno())
        train()
