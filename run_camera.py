"""Local entry point for the archived mix adapter and the official GenDoP text model."""
import argparse
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "outputs/GenDoP"))
from project_paths import GENDOP_REPO as UPSTREAM, WEIGHT_ROOT as WEIGHTS

MIX = ROOT / "outputs/GenDoP/inference/infer_mix.py"
ADAPTER = WEIGHTS / "mix/half.pt"
BACKBONE = WEIGHTS / "GenDoP/text_motion.safetensors"
DEFAULT_FRAME = UPSTREAM / "assets/examples/text_rgbd/case3_rgb.png"
PROMPT_FILE = ROOT / "prompt.txt"


def draw_mix(frames, image_path):
    import numpy as np
    sys.path.insert(0, str(UPSTREAM))
    spec = importlib.util.spec_from_file_location("gendop_official_eval", UPSTREAM / "eval.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    poses = np.array([frame["transform_matrix"] for frame in frames])
    official.draw_json(poses, str(image_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mix", "gendop"])
    parser.add_argument("--text", help="Override the English prompt in prompt.txt for this run")
    condition = parser.add_mutually_exclusive_group()
    condition.add_argument("--image", type=Path, help="First RGB frame for mix (default: bundled case3)")
    condition.add_argument("--text-only", action="store_true", help="Run without a first frame")
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--checkpoint", type=Path,
                        help="mix: deployed half-strength adapter; gendop: compatible text-motion safetensors")
    args = parser.parse_args()
    if args.model == "gendop" and args.image is not None:
        parser.error("The official text_motion checkpoint takes text only. Use --image with mix.")

    if args.text is None and not PROMPT_FILE.is_file():
        parser.error(f"Write a movement description to {PROMPT_FILE} or use --text.")
    prompt = (args.text if args.text is not None else PROMPT_FILE.read_text(encoding="utf-8-sig")).strip()
    if not prompt:
        parser.error("The movement description must not be blank.")

    checkpoint = (args.checkpoint or (ADAPTER if args.model == "mix" else BACKBONE)).resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    if args.model == "gendop" and checkpoint.suffix.lower() != ".safetensors":
        parser.error("Choose a GenDoP text_motion .safetensors file.")
    if args.model == "mix" and args.checkpoint is not None:
        if checkpoint.suffix.lower() != ".pt":
            parser.error("Choose a mix deployment .pt file.")
        import torch
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        strength = payload.get("residual_strength") if isinstance(payload, dict) else None
        if not isinstance(strength, (int, float)) or not math.isfinite(strength):
            parser.error("Choose an exported mix adapter with residual_strength metadata, e.g. weights/mix/half.pt.")
    if args.model == "mix" and not args.text_only:
        image = (args.image or DEFAULT_FRAME).resolve()
        if not image.is_file():
            parser.error(f"First frame does not exist: {image}")

    label = "mix_text_only" if args.model == "mix" and args.text_only else args.model
    run_dir = ROOT / "outputs/camera_runs" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{label}"
    run_dir.mkdir(parents=True, exist_ok=False)
    data_file = run_dir / f"{args.model}_transforms_pred.json"
    preview = run_dir / f"{args.model}_traj.png"
    env = dict(os.environ, GENDOP_REPO=str(UPSTREAM), FILM_DEMO_WEIGHTS=str(WEIGHTS),
               MPLBACKEND="Agg", PYTHONUTF8="1", HF_HUB_OFFLINE="1")
    if args.model == "mix":
        inputs = ["--text-only"] if args.text_only else ["--image", str(image)]
        command = [str(MIX), *inputs, "--text", prompt, "--seed", str(args.seed),
                   "--checkpoint", str(checkpoint), "--output", str(data_file)]
    else:
        command = [str(UPSTREAM / "eval.py"), "ArAE", "--cond_mode", "text", "--text", prompt,
                   "--seed", str(args.seed), "--workspace", str(run_dir), "--name", "gendop",
                   "--resume", checkpoint.as_posix()]
    print(f"Prompt: {prompt}\nCheckpoint: {checkpoint}\nOutput directory: {run_dir}", flush=True)
    subprocess.run([sys.executable, *command], cwd=UPSTREAM, env=env, check=True)
    frames = json.loads(data_file.read_text(encoding="utf-8"))["frames"]
    if args.model == "mix":
        os.environ["MPLBACKEND"] = "Agg"
        draw_mix(frames, preview)
    if not preview.is_file():
        raise FileNotFoundError(preview)
    print(f"Trajectory ({len(frames)} frames): {data_file}\nPreview: {preview}")


if __name__ == "__main__":
    main()
