"""Offline mix inference using the archived half-strength adapter and the July decoder.

Run with the Python environment under external/GenDoP/.venv.
The checkpoint already includes the deployment strength of 0.5.
"""
import argparse
import json
import math
import os
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import GENDOP_REPO, MIX_CHECKPOINT, PROJECT_ROOT, WEIGHT_ROOT

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

ARCHIVE = Path(__file__).resolve().parent
PROJECT = PROJECT_ROOT
GENDOP = GENDOP_REPO
WEIGHTS = WEIGHT_ROOT / "GenDoP/text_motion.safetensors"
CHECKPOINT = ARCHIVE.parent / "DataDoP/training_full/dgca_followup/mix/training/models/half.pt"
if not CHECKPOINT.is_file():
    CHECKPOINT = MIX_CHECKPOINT
LENGTH = 300
sys.path.insert(0, str(GENDOP))


class Adapter(nn.Module):
    """Adds scores only to coordinate tokens 3..259. No retrieval at deployment."""

    def __init__(self, width=128):
        super().__init__()
        self.hidden = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        self.image = nn.Linear(512, width)
        self.slot = nn.Embedding(10, width)
        self.phase = nn.Embedding(3, width)
        self.fuse = nn.Sequential(nn.LayerNorm(width), nn.GELU())
        self.hint = nn.Linear(width, 6)
        self.correction = nn.Sequential(nn.Linear(width + 6, width), nn.GELU(), nn.Linear(width, 257))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def token_features(self, h, visual, token_positions):
        positions = token_positions.long().to(h.device)
        phase = torch.div(positions.clamp_min(0), 100, rounding_mode="floor").clamp_max(2)
        image = F.normalize(visual.float(), dim=-1) * math.sqrt(512)
        return self.fuse(self.hidden(h.float()) + self.image(image)[:, None]
                         + self.slot(positions.remainder(10)) + self.phase(phase))

    def predict(self, h, visual, token_positions):
        features = self.token_features(h, visual, token_positions)
        local_motion = self.hint(features)
        delta = self.correction(torch.cat([features, local_motion], dim=-1))
        return F.pad(delta, (3, 0)), local_motion

    def forward(self, h, visual, token_positions):
        return self.predict(h, visual, token_positions)[0]


def load_adapter(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    adapter = Adapter(width=checkpoint["width"])
    adapter.load_state_dict(checkpoint["state_dict"], strict=True)
    return adapter.eval()


def save_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    tmp.replace(path)


def build_model():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from core.models import LMM
    from core.options import config_defaults
    from core.utils import monkey_patch_transformers
    from safetensors.torch import load_file

    options = replace(
        config_defaults["ArAE"],
        resume=str(WEIGHTS),
        geometry_token_offset=0,
        cond_mode="text",
        checkpointing=False,
    )
    model = LMM(options)
    model.load_state_dict(load_file(str(WEIGHTS)), strict=True)
    monkey_patch_transformers()
    return model.requires_grad_(False).eval().half().cuda()


def canonical(poses, normalise_scale):
    poses = np.asarray(poses, dtype=np.float64)
    aligned = np.linalg.solve(poses[0], poses)
    if normalise_scale:
        aligned[:, :3, 3] /= np.linalg.norm(aligned[:, :3, 3], axis=1).max() + 1e-5
    return aligned


def bin_scores(scores, step, protocol, delta=None):
    # Preserve native categorical RNG lanes for pairing with the released decoder.
    if delta is not None:
        scores[:, :257] += delta[:, 3:260]
    if protocol == "full":
        scores[:, 257:] = -torch.inf
    else:
        scores[:, :2] = -torch.inf
        if step % 10 != 1:
            scores[:, 2] = -torch.inf
    return scores


@torch.inference_mode()
def rollout(model, captions, seeds, protocol, adapter=None, images=None, device="cuda"):
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    ids = torch.full((len(seeds), 1), model.opt.bos_token_id, device=device, dtype=torch.long)
    count = LENGTH + (protocol == "july")
    output = torch.empty((len(seeds), count), device=device, dtype=torch.long)
    positions = torch.arange(LENGTH, device=device)
    with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext():
        condition = model.encode_cond(captions)["cond_embeds"]
        core = model.mesh_decoder.model
        first = torch.cat((condition, core.embd(ids)), dim=1)
        cache = None
        for step in range(count):
            if step == 0:
                result = core(inputs_embeds=first, use_cache=True)
            else:
                result = core(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            hidden = result.last_hidden_state[:, -1:, :]
            scores = model.mesh_decoder.lm_head(hidden)[:, 0].float()
            delta = None
            if adapter is not None and step < LENGTH:
                with torch.autocast("cuda", enabled=False):
                    delta = adapter(hidden.float(), images, positions[step:step + 1])[:, 0]
            scores = bin_scores(scores, step, protocol, delta)
            cutoff = scores.topk(10, dim=1).values[:, -1:]
            probs = torch.softmax(scores.masked_fill(scores < cutoff, -torch.inf), dim=1)
            ids = torch.cat([
                torch.multinomial(row[None], 1, generator=rng)
                for row, rng in zip(probs, rngs)
            ])
            output[:, step] = ids[:, 0]
    native = []
    for row in output.cpu().numpy():
        eos = np.flatnonzero(row == 2) if protocol == "july" else []
        native.append(row[:eos[0] + 1] if len(eos) else row)
    return native


def decode(native, protocol):
    if len(native) != LENGTH + (protocol == "july"):
        return None, "early_eos_or_wrong_length"
    q = np.asarray(native[:LENGTH], dtype=np.float64).reshape(30, 10)
    if (q < (3 if protocol == "july" else 0)).any() or (q > (259 if protocol == "july" else 256)).any():
        return None, "invalid_native_id"
    # July infer.py applies the affine inverse without clipping to 0..256.
    quat = q[:, :4] / 128. - 1.
    if (np.linalg.norm(quat, axis=1) == 0).any():
        return None, "zero_quaternion"
    if (q[:, 7:9] <= 0).any():
        return None, "nonpositive_focal"
    poses = np.repeat(np.eye(4)[None], 30, axis=0)
    poses[:, :3, :3] = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    poses[:, :3, 3] = q[:, 4:7] / 128. - 1.
    return poses, "valid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    condition = parser.add_mutually_exclusive_group(required=True)
    condition.add_argument("--image", type=Path, help="First RGB frame")
    condition.add_argument("--text-only", action="store_true",
                           help="Run the trained mix adapter with its visual input set to zero")
    parser.add_argument("--text", required=True, help="English camera movement description")
    parser.add_argument("--output", type=Path, required=True, help="Output camera trajectory JSON")
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="Trained half-strength mix adapter")
    args = parser.parse_args()

    adapter = load_adapter(args.checkpoint).requires_grad_(False).eval().cuda()
    if args.text_only:
        visual = adapter.image.weight.new_zeros((1, adapter.image.in_features))
    else:
        import clip
        from PIL import Image

        encoder, preprocess = clip.load(str(WEIGHT_ROOT / "clip/ViT-B-32.pt"), device="cuda", jit=False)
        with torch.inference_mode(), Image.open(args.image) as image:
            pixels = preprocess(image.convert("RGB"))[None].cuda()
            visual = F.normalize(encoder.encode_image(pixels).float(), dim=-1)
        del encoder
    native = rollout(build_model(), [args.text], [args.seed], "july", adapter, visual)[0]
    poses, status = decode(native, "july")
    if status != "valid":
        raise ValueError(status)
    bins = native[:LENGTH].reshape(30, 10)
    frames = [
        {
            "index": i,
            "transform_matrix": matrix.tolist(),
            "fl_x": 20.0 * float(bins[i, 7]),
            "fl_y": 20.0 * float(bins[i, 8]),
            "scale_bin": int(bins[i, 9]),
        }
        for i, matrix in enumerate(canonical(poses, False))
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {
        "model": "mix", "protocol": "july", "prompt": args.text, "seed": args.seed,
        "conditioning": "text_only_zero_visual" if args.text_only else "text_and_first_frame",
        "position_units": "GenDoP normalized translation, relative to the first predicted camera",
        "w": 512, "h": 512, "cx": 256, "cy": 256, "frames": frames,
    })
    print(f"mix (july): {len(frames)} camera poses saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
