"""Train the mixed demonstration weights or the motion-aligned targets on the original paired split."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from writer_lock import lock_writer, unlock_writer

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
PAIRED = FULL / "paired_win"
sys.path.insert(0, str(PAIRED))
import pair_data
import train_pair
import warmup


class DemonstrationTargets:
    def __init__(self, variant):
        if variant not in ("mix", "event"):
            raise ValueError(variant)
        self.variant = variant
        self.signature = {
            "variant": variant,
            "learned_weight_fraction": 0.75,
            "uniform_weight_fraction": 0.25,
            "implementation_sha256": {
                p.name: warmup.sha(p) for p in (
                    Path(__file__), Path(warmup.__file__), Path(train_pair.__file__), Path(train_pair.cl.__file__)
                )
            },
        }
        self.cache = HERE / "event_targets"
        if variant == "event":
            metadata = warmup.read_json(self.cache / "ready.json")
            expected = {
                "manifest_sha256": warmup.sha(FULL / "data/manifest.csv"),
                "references_sha256": warmup.sha(FULL / "data/train_references.npy"),
                "target_candidates_sha256": warmup.sha(self.cache / "target_candidates.npy"),
                "phases_sha256": warmup.sha(self.cache / "phases.npy"),
                "queries": 19314,
                "candidates_per_query": 32,
            }
            for key, value in expected.items():
                if metadata[key] != value:
                    raise ValueError(f"Event cache mismatch for {key}")
            self.signature["event_targets_sha256"] = warmup.sha(self.cache / "ready.json")

    def bind(self, mean, std, device):
        if self.variant == "event":
            raw = np.load(self.cache / "target_candidates.npy", allow_pickle=False)
            phases = np.load(self.cache / "phases.npy", allow_pickle=False)
            if raw.shape != (19314, 32, 3, 6) or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError("Invalid A-only demonstration movement target array")
            if phases.shape != (19314, 300) or phases.dtype != np.uint8 or phases.max() > 2:
                raise ValueError("Invalid A-only query phase assignment")
            movement = (torch.from_numpy(raw).to(device) - mean.to(device)) / std.to(device)
            query_phase = torch.from_numpy(phases).to(device)

        def target_for(ids, neighbors, weights, canonical_motions, fixed_phase):
            # The selector always receives its usual descriptors. Its softmax remains in the gradient path.
            mixed = weights * 0.75 + 0.25 / weights.shape[1]
            if self.variant == "event":
                segment_targets = (mixed[..., None, None] * movement[ids]).sum(1)
                phase = query_phase[ids].long()
                return segment_targets.gather(1, phase[..., None].expand(-1, -1, 6))
            segment_targets = (mixed[..., None, None] * canonical_motions[neighbors]).sum(1)
            return segment_targets[:, fixed_phase, :]

        return target_for


def train(variant):
    targets = DemonstrationTargets(variant)
    directory = HERE / variant
    directory.mkdir(parents=True, exist_ok=True)
    # A process lock releases on exit, including abnormal termination.
    with (directory / "train.lock").open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        lock_writer(lock.fileno())
        try:
            a, feedback, held = pair_data.partition()
            if (len(a), len(feedback), len(held)) != (19314, 3508, 1321):
                raise ValueError("Unexpected paired experiment split")
            feedback_ids = np.asarray([int(r["index"]) for r in feedback], dtype="<i8")
            protocol = {
                "demo_targets": targets.signature,
                "manifest_sha256": pair_data.SPLIT_SHA,
                "references_sha256": warmup.sha(FULL / "data/train_references.npy"),
                "feedback_sha256": hashlib.sha256(feedback_ids.tobytes()).hexdigest(),
                "counts": {"train": len(a), "feedback": len(feedback), "validation": len(held)},
                "warmup_epochs": warmup.dgca.EPOCHS,
                "sampled_rounds": 2,
            }
            path = directory / "protocol.json"
            if path.exists():
                if warmup.read_json(path) != protocol:
                    raise ValueError(f"Previous inputs or training configuration differ in {directory}")
            else:
                train_pair.cl.write_json(path, protocol)
            print(json.dumps(protocol, ensure_ascii=False), flush=True)
            warmup.fit("selector", feedback_global_ids=feedback_ids,
                       output_dir=directory / "warmup", demo_targets=targets)
            # The original runner starts its second stage in a fresh Python process with this setting.
            torch.set_num_threads(2)
            torch.set_float32_matmul_precision("highest")
            train_pair.run(experiment_dir=directory, demo_targets=targets)
        finally:
            lock.seek(0)
            unlock_writer(lock.fileno())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("mix", "event"))
    train(parser.parse_args().variant)
