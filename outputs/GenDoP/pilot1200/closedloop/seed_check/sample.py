"""Repeat frozen July free generation on T using a paired fresh draw for every shot."""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parent
PILOT = EXPERIMENT.parent
sys.path.insert(0, str(PILOT / "aligned/scripts"))
from evaluate_aligned import CODEC, old, load_adapter, rollout, store_rollout

ROOT_SEEDS = (20261124, 20261125)
CHECKPOINTS = {
    "baseline": (old.WEIGHTS, "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab"),
    "previous_half": (EXPERIMENT/"control_previous_half/previous_half.pt", "083262d1c7706d583465bb40c601c50a5d72b15cd204b8385cfdac33d3986eda"),
    "new_half": (EXPERIMENT/"models/calibrated.pt", "91f9124ce3dcc9a7674ee9c1e66abace5de89ea86461e8ebb43d279658dae52b"),
}
SPLIT_HASH = "08376a40462ca8a14add7f1a2a1d1f2db591054c95448cbc0c28d08cdfa76142"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for buf in iter(lambda: file.read(8 * 1024 * 1024), b""):
            result.update(buf)
    return result.hexdigest()


def shot_seed(root_seed, clip):
    return int.from_bytes(hashlib.sha256(f"{root_seed}/{clip}".encode()).digest()[:4], "little")


def reusable(path, seed, fingerprint):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as record:
        return (int(record["seed"]) == seed and str(record["checkpoint_sha256"]) == fingerprint
                and str(record["protocol"]) == "july" and str(record["codec"]) == CODEC)


def generate(model, method, root_seed, clips):
    started = time.perf_counter()
    checkpoint, fingerprint = CHECKPOINTS[method]
    adapter = None if method == "baseline" else load_adapter(checkpoint).eval().requires_grad_(False).cuda()
    folder = OUT / str(root_seed) / "rollouts" / method
    written = 0
    for begin in range(0, len(clips), 8):
        peers = clips[begin:begin+8]
        seeds = [shot_seed(root_seed, key) for key in peers]
        paths = [folder / (c + ".npz") for c in peers]
        if all(reusable(path, s, fingerprint) for path,s in zip(paths,seeds)):
            continue
        requests = [old.request_for(key, adapter is not None) for key in peers]
        images = None if adapter is None else torch.tensor(np.stack([image for _,image in requests]),
                                                            dtype=torch.float32, device="cuda")
        ids = rollout(model, [caption for caption,_ in requests], seeds, "july", adapter, images)
        for path, seq, seed in zip(paths, ids, seeds):
            store_rollout(path, seq, "july", seed, fingerprint)
        written += len(peers)
    seconds = round(time.perf_counter() - started, 2)
    result = dict(root_seed=root_seed, method=method, n=len(clips), new=written, seconds=seconds,
                  checkpoint_sha256=fingerprint, top_k=10, batch_size=8, protocol="july")
    old.save_json(OUT / str(root_seed) / (method + "_timing.json"), result)
    print(result, flush=True)


def main():
    assert digest(PILOT / "data/manifest.csv") == SPLIT_HASH
    for checkpoint, expected in CHECKPOINTS.values():
        assert digest(checkpoint) == expected
    clips = [r["clip_id"] for r in old.read_test()]
    assert all(old.stable_seed(key) == shot_seed(old.SEED,key) for key in clips)
    all_seeds = [shot_seed(root,key) for root in (old.SEED,*ROOT_SEEDS) for key in clips]
    assert len(set(all_seeds)) == len(all_seeds)
    model = old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    for root in ROOT_SEEDS:
        folder = OUT / str(root)
        folder.mkdir(exist_ok=True)
        text = "clip_id,seed\n" + "".join(f"{c},{shot_seed(root,c)}\n" for c in clips)
        (folder / "seeds.csv").write_bytes(text.encode("utf-8"))
        print(root,"seeds.csv sha256",digest(folder / "seeds.csv"),flush=True)
        for method in CHECKPOINTS:
            generate(model,method,root,clips)


if __name__ == "__main__":
    main()
