"""Run the two sampled-prefix updates for the full-data demonstration KL model."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kl_pilot"))
import study
import full_study
import rounds


def run():
    full_study.configure_full(study)
    all_a, train, feedback, held = study.splits()
    if study.ROOT != HERE or (len(train), len(feedback), len(held)) != (19314, 3508, 1321):
        raise ValueError("Full K2 requires the registered full training, feedback and validation splits")
    if [r["clip_id"] for r in train] != [r["clip_id"] for r in all_a]:
        raise ValueError("Full K2 must train on every A shot")
    warm = HERE / "K2" / "warm"
    done = json.loads((warm / "complete.json").read_text(encoding="utf-8"))
    if done["epochs"] != 10 or done["steps"] != 48290 or done["selector_steps"] != 9658:
        raise ValueError("Incomplete full-data warmup checkpoint")
    for name in ("adapter.pt", "selector.pt"):
        if rounds.cl.digest(warm / name) != done["outputs"][name]:
            raise ValueError(f"Warmup checksum mismatch for {name}")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    rounds.run("K2")


if __name__ == "__main__":
    run()
