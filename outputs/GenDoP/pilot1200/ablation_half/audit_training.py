"""Verify the three matched training lineages, deployment scale and actual runtimes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
ALIGNED = PILOT / "aligned"
META = PILOT / "closedloop"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_arm(arm, groups, split_hash, candidates_hash):
    folder = META if arm == "meta" else ROOT / arm
    warm = read(ALIGNED / f"train_logs/{arm}.json")
    assert (warm["steps"], warm["epochs"], warm["batch"], warm["seed"]) == (2000, 10, 4, 20261123)
    assert (warm["train_count"], warm["outer_count"]) == (800, 200)
    assert warm["outer_updates"] == (400 if arm == "meta" else 0)
    initial = ALIGNED / f"models/{arm}.pt"
    rounds = []
    for round_number in (1, 2):
        rdir = folder / f"round{round_number}"
        info = read(rdir / "training.json")
        assert info["behavior_sha256"] == digest(initial)
        assert info["split_sha256"] == split_hash
        assert info["candidates_sha256"] == (None if arm == "plain" else candidates_hash)
        assert info["adapter_updates"] == 200 and info["selector_updates"] == (50 if arm == "meta" else 0)
        assert [x["step"] for x in info["updates"]] == list(range(1, 201))
        sampling_sec = 0.
        for group in ("A", "B"):
            collection = read(rdir / group / "summary.json")
            assert collection["policy_sha256"] == info["behavior_sha256"]
            assert collection["dataset_manifest_sha256"] == split_hash and collection["batch_size"] == 16
            assert collection["count"] == len(groups[group])
            for key in groups[group]:
                with np.load(rdir / group / (key + ".npz")) as data:
                    seed_key = f'20261123/train-rollout/{round_number}/{key}'
                    expected_seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:4], "little")
                    assert int(data["seed"]) == expected_seed
                    assert str(data["checkpoint_sha256"]) == info["behavior_sha256"]
                    assert str(data["clip_id"]) == key and str(data["split"]) == group
            sampling_sec += collection["elapsed_seconds"]
        initial = rdir / "models" / ("meta.pt" if arm == "meta" else "adapter.pt")
        assert info["output_sha256"] == digest(initial)
        rounds.append(dict(round=round_number, source=info["behavior_sha256"], full=info["output_sha256"],
                           updates=info["adapter_updates"], outer_updates=info["selector_updates"],
                           sampling_seconds=sampling_sec, update_seconds=info["seconds"],
                           rollout=info["rollout"]))
    half_path = folder / "models" / ("calibrated.pt" if arm == "meta" else "half.pt")
    full = torch.load(initial, map_location="cpu", weights_only=True)["state_dict"]
    half = torch.load(half_path, map_location="cpu", weights_only=True)
    assert half["source_sha256"] == digest(initial) and half["residual_strength"] == .5
    assert set(full) == set(half["state_dict"])
    for key, tensor in full.items():
        scale = .5 if key in {"correction.2.weight", "correction.2.bias"} else 1.
        assert torch.equal(half["state_dict"][key], tensor * scale)
    return dict(warmup_checkpoint_sha256=rounds[0]["source"],
                trainable_adapter_parameters=sum(t.numel() for t in full.values()),
                selector_parameters=warm["selector_parameters"],
                warmup_seconds=warm["train_seconds"], total_adapter_steps=2400,
                total_selector_steps=warm["outer_updates"] + sum(r["outer_updates"] for r in rounds),
                closedloop_sampling_seconds=sum(r["sampling_seconds"] for r in rounds),
                closedloop_update_seconds=sum(r["update_seconds"] for r in rounds),
                rounds=rounds, alpha=0.5, deployment_sha256=digest(half_path))


if __name__ == "__main__":
    torch.set_num_threads(2)
    manifest = PILOT / "data/manifest.csv"
    split_hash = digest(manifest)
    cand = ALIGNED / "train_logs/train_references.csv"
    cand_hash = digest(cand)
    previous = read(META / "checks/training_audit.json")
    backbone_hash = digest(PILOT.parents[2] / "weights/GenDoP/text_motion.safetensors")
    assert backbone_hash == previous["actual_frozen_backbone_sha256"]
    assert cand_hash == previous["fixed_candidates_sha256"]
    assert split_hash == digest(ALIGNED / "data/manifest.csv")
    with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["source_id"] for r in rows}) == len(rows) == 1200
    groups = {s: sorted(r["clip_id"] for r in rows if r["split"] == s) for s in ("A", "B", "T")}
    assert [len(groups[s]) for s in ("A", "B", "T")] == [800, 200, 200]
    result = dict(backbone_sha256=backbone_hash, split_sha256=split_hash,
                  fixed_demo_candidates_sha256=cand_hash,
                  training_rollout_residual_strength=1, inference_residual_strength=.5,
                  arms={arm: verify_arm(arm, groups, split_hash, cand_hash)
                        for arm in ("plain", "uniform", "meta")})
    path = ROOT / "training_audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for arm, stats in result["arms"].items():
        print(arm, stats["total_adapter_steps"], stats["total_selector_steps"],
              stats["warmup_seconds"], stats["closedloop_sampling_seconds"], stats["closedloop_update_seconds"])
