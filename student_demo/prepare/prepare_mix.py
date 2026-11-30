"""Freeze local mix generations. Only a shot's first RGB frame, caption and seeds enter inference."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

DEMO = Path(__file__).resolve().parents[1]
PROJECT = DEMO.parent
GEN = PROJECT / "outputs/GenDoP"
WEIGHTS = Path(os.environ.get("FILM_DEMO_WEIGHTS", PROJECT / "weights"))


def load_mix(path):
    spec = importlib.util.spec_from_file_location("archived_mix", path)
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    return decoder


def encode_first_frames(shot_root, rows, clip_weights):
    import clip
    from PIL import Image
    import torch
    from torch.nn import functional as F

    encoder, preprocess = clip.load(str(clip_weights), device="cuda", jit=False)
    features = []
    for start in range(0, len(rows), 8):
        pixels = []
        for row in rows[start:start + 8]:
            with Image.open(shot_root / row["clip_id"] / "rgb.png") as image:
                pixels.append(preprocess(image.convert("RGB")))
        image_batch = torch.stack(pixels).cuda()
        with torch.inference_mode():
            features.append(F.normalize(encoder.encode_image(image_batch).float(), dim=-1).cpu())
    return torch.cat(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEMO / "data/cases.json")
    parser.add_argument("--output", type=Path, default=DEMO / "data/mix_paths.npz")
    parser.add_argument("--shots", type=Path, default=GEN / "DataDoP/shots")
    parser.add_argument("--clip-weights", type=Path, default=WEIGHTS / "clip/ViT-B-32.pt")
    parser.add_argument("--decoder", type=Path, default=GEN / "inference/infer_mix.py")
    parser.add_argument("--adapter", type=Path, default=None,
                        help="Deployment half.pt checkpoint; defaults to the mix decoder's checkpoint")
    args = parser.parse_args()
    import torch

    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    rows = data["cases"] if isinstance(data, dict) else data
    identifiers = [r["clip_id"] for r in rows]
    seeds = np.array([row["seeds"] for row in rows], dtype=np.int64)
    if len(set(identifiers)) != len(rows) or seeds.shape != (len(rows), 3):
        raise ValueError("Expected unique clips with three paired seeds each.")

    decoder = load_mix(args.decoder)
    features = encode_first_frames(args.shots, rows, args.clip_weights)
    torch.cuda.empty_cache()
    model = decoder.build_model()
    adapter = decoder.load_adapter(args.adapter or decoder.CHECKPOINT).requires_grad_(False).eval().cuda()
    poses = np.full((len(rows), 3, 30, 4, 4), np.nan, dtype=np.float64)
    valid = np.zeros((len(rows), 3), dtype=bool)
    statuses = np.full((len(rows), 3), "", dtype="<U36")
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        visuals = features[start:start + len(batch)].cuda()
        for repeat in range(3):
            captions = [row["caption"] for row in batch]
            rng_seeds = seeds[start:start + len(batch), repeat].tolist()
            outputs = decoder.rollout(model, captions, rng_seeds, "july", adapter, visuals)
            for index, tokens in enumerate(outputs, start):
                shot, status = decoder.decode(tokens, "july")
                statuses[index, repeat] = status
                if shot is not None:
                    poses[index, repeat] = decoder.canonical(shot, False)
                    valid[index, repeat] = True
            print(f"Generated shots {start + 1}..{start + len(batch)}, seed column {repeat + 1}.", flush=True)

    if not np.isfinite(poses[valid]).all() or not (statuses != "").all():
        raise ValueError("Missing or non-finite output.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.stem + ".partial.npz")
    np.savez_compressed(partial, clip_ids=np.array(identifiers), seeds=seeds,
                        poses=poses, valid=valid, decode_status=statuses)
    partial.replace(args.output)
    print(dict(Counter(statuses.ravel().tolist())), flush=True)


if __name__ == "__main__":
    main()
