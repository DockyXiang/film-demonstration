"""Collect matched A/B rollouts of the plain or uniform policy for one training round."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
sys.path.insert(0, str(PILOT / "closedloop/scripts"))
import sample_training
import train_closedloop


def initial_checkpoint(arm, round_number):
    if round_number == 1:
        return PILOT / "aligned/models" / (arm + ".pt")
    return ROOT / arm / "round1/models/adapter.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["plain", "uniform"])
    parser.add_argument("--round", type=int, required=True, choices=[1, 2])
    args = parser.parse_args()
    args.batch_size = 16
    checkpoint = initial_checkpoint(args.arm, args.round)
    groups = train_closedloop.get_groups()
    backbone = sample_training.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in backbone.parameters())
    adapter = sample_training.load_adapter(checkpoint).eval().requires_grad_(False).cuda()
    fingerprint = train_closedloop.file_hash(checkpoint)
    # Only redirect the collector's output folder. Split, query source, seed
    # function, sampler, storage format and independent token checks stay the same.
    sample_training.ROOT = ROOT / args.arm
    for split in ("A", "B"):
        sample_training.collect_split(backbone, adapter, groups[split], split, args, fingerprint)
