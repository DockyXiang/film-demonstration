"""Prepare train-time GenDoP features and separate image-only inputs for free generation."""
import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_paths import GENDOP_REPO, WEIGHT_ROOT

import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[2]
REPO = GENDOP_REPO
sys.path.insert(0, str(REPO))
from core.models import LMM
from core.options import config_defaults
from core.utils import camera_to_token_single


def trajectory(data):
    poses = np.asarray([x["transform_matrix"] for x in data["frames"]], dtype=np.float64)
    if poses.shape != (120, 4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"unexpected camera sequence: {poses.shape}")
    m = poses[:120:4].copy()
    if not np.allclose(m[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("invalid homogeneous transforms")
    m = np.linalg.inv(m[0]) @ m
    rot = m[:, :3, :3]
    if np.max(np.abs(rot.transpose(0, 2, 1) @ rot - np.eye(3))) > 2e-4 or np.min(np.linalg.det(rot)) < .999:
        raise ValueError("invalid rotations")
    scale = np.linalg.norm(m[:, :3, 3], axis=1).max() + 1e-5
    m[:, :3, 3] /= scale
    delta = np.linalg.inv(m[:-1]) @ m[1:]
    steps = np.column_stack((delta[:, :3, 3], Rotation.from_matrix(delta[:, :3, :3]).as_rotvec()))
    phases = np.stack([x.mean(axis=0) for x in np.array_split(steps, 3)])
    w, h = data["w"], data["h"]
    intrinsic = [512 * data["fl_x"]/w, 512 * data["fl_y"]/h, 512 * data["cx"]/w,
                 512 * data["cy"]/h, 512., 512.]
    cameras = np.column_stack((m[:, :3, :].reshape(30, 12), np.tile(intrinsic, (30, 1))))
    values = camera_to_token_single(torch.from_numpy(cameras).float())
    geom = ((values[:, :7] + 1) * 128).clamp(0, 256).long()
    focal = (values[:, 7:] * (256 / 10)).clamp(0, 256).long()
    scale_tokens = torch.full((30, 1), (math.log10(scale) + 2) * 64).clamp(0, 256).long()
    tokens = torch.cat([geom, focal, scale_tokens], dim=1).reshape(-1).numpy() + 3
    return dict(c2w=m.astype("float32"), scale=np.float32(scale), tokens=tokens,
                steps=steps.astype("float32"), motion=phases.astype("float32"))


def destination(kind, key, extension):
    return ROOT / kind / (key + extension)


def atomic_numpy(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("wb") as stream:
        write(stream)
    os.replace(tmp, path)


@torch.inference_mode()
def process(group, gen, vision, preprocess):
    images, captions, geoms = [], [], []
    for key, folder in group:
        caption = json.loads((folder / "caption.json").read_text(encoding="utf-8-sig"))["Movement"].strip()
        if not caption:
            raise ValueError(f"empty Movement: {key}")
        captions.append(caption)
        with Image.open(folder / "rgb.png") as img:
            images.append(preprocess(img.convert("RGB")))
        geoms.append(trajectory(json.loads((folder / "poses.json").read_text(encoding="utf-8-sig"))))
    images = torch.stack(images).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        visual = F.normalize(vision.encode_image(images).float(), dim=-1).cpu().numpy()
        cliptext = F.normalize(vision.encode_text(clip.tokenize(captions, truncate=True).cuda()).float(), dim=-1).cpu().numpy()
        cond = gen.encode_cond(captions)["cond_embeds"]
        targets = torch.from_numpy(np.stack([g["tokens"] for g in geoms])).cuda()
        bos = torch.full_like(targets[:, :1], gen.opt.bos_token_id)
        prefix = torch.cat((bos, targets[:, :-1]), dim=1)
        embeddings = torch.cat((cond, gen.mesh_decoder.model.embd(prefix)), dim=1)
        hidden = gen.mesh_decoder.model(inputs_embeds=embeddings, use_cache=False).last_hidden_state[:, cond.size(1):]
        logits = gen.mesh_decoder.lm_head(hidden)
        if hidden.shape[1:] != (300, 1024) or not torch.isfinite(logits).all() or not torch.isfinite(hidden).all():
            raise ValueError("invalid frozen-model cache")
        hs, scores = hidden.half().cpu().numpy(), logits.half().cpu().numpy()
    for j, (key, _) in enumerate(group):
        atomic_numpy(destination("queries", key, ".npy"), lambda f: np.save(f, visual[j]))
        atomic_numpy(destination("features", key, ".npz"), lambda f: np.savez(
            f, **geoms[j], visual=visual[j], text=cliptext[j], h=hs[j], logits=scores[j]))


def get_ready():
    final = ROOT / "data" / "manifest.csv"
    if final.exists():
        with final.open(encoding="utf-8-sig", newline="") as f:
            ids = [row["clip_id"] for row in csv.DictReader(f)]
        if len(ids) != 1200 or len(set(ids)) != 1200:
            raise RuntimeError("final manifest must have 1200 unique IDs")
        return ids, True
    partial = ROOT / "data" / "manifest.partial.csv"
    if partial.exists():
        with partial.open(encoding="utf-8-sig", newline="") as f:
            return [r["clip_id"] for r in csv.DictReader(f) if r.get("clip_id")], False
    return [], False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    checkpoint = WEIGHT_ROOT / "GenDoP/text_motion.safetensors"
    opt = replace(config_defaults["ArAE"], resume=str(checkpoint), checkpointing=False, cond_mode="text")
    gen = LMM(opt)
    gen.load_state_dict(load_file(str(checkpoint)), strict=True)
    gen.requires_grad_(False).eval().half().cuda()
    vision, preprocess = clip.load(str(WEIGHT_ROOT / "clip/ViT-B-32.pt"), device="cuda", jit=False)
    vision.eval().requires_grad_(False)
    if args.smoke:
        import tempfile
        global ROOT
        with tempfile.TemporaryDirectory() as tmpdir:
            ROOT = Path(tmpdir)
            src = REPO / "assets/examples/text_rgbd"
            for dest, source in [("rgb.png","rgb.png"),("poses.json","transforms_cleaning.json"),("caption.json","caption.json")]:
                (ROOT / dest).write_bytes((src / ("case1_" + source)).read_bytes())
            process([("case1",ROOT)],gen,vision,preprocess)
            with np.load(destination("features","case1",".npz")) as d:
                print("smoke", {k: d[k].shape for k in d.files}, flush=True)
        return
    print("GenDoP and CLIP loaded", flush=True)
    last_report = 0
    while True:
        ids, final = get_ready()
        todo = [(key, ROOT/"data/shots"/key) for key in ids
                if not destination("features", key, ".npz").exists()]
        for i in range(0, len(todo), args.batch_size):
            process(todo[i:i+args.batch_size], gen, vision, preprocess)
            done = len(ids) - len(todo) + min(i + args.batch_size, len(todo))
            if done >= last_report + 40 or (final and done == len(ids)):
                print("cached", done, "/", len(ids), flush=True)
                last_report = done
        if final or not args.watch:
            break
        time.sleep(4)


if __name__ == "__main__":
    main()
