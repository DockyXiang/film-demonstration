"""Prepare the local Windows environment used by run.cmd."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external" / "GenDoP"
REVISION = "26099d0b5bdb5307701fd81cb41ab2ff0acea0c8"
PATCH = ROOT / "patches" / "gendop-geometry-ids.patch"
VENV = UPSTREAM / ".venv"
PYTHON = VENV / "Scripts" / "python.exe"


def prepare_upstream():
    if not (UPSTREAM / ".git").exists():
        UPSTREAM.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", "https://github.com/3DTopia/GenDoP.git", UPSTREAM], check=True)
        subprocess.run(["git", "checkout", "--detach", REVISION], cwd=UPSTREAM, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip()
    if head != REVISION:
        sys.exit(f"{UPSTREAM} has revision {head}. This experiment requires {REVISION}.")
    reverse = subprocess.run(["git", "apply", "--reverse", "--check", PATCH], cwd=UPSTREAM, capture_output=True)
    if reverse.returncode:
        subprocess.run(["git", "apply", PATCH], cwd=UPSTREAM, check=True)


def prepare_environment():
    if not PYTHON.is_file():
        if not (3, 11) <= sys.version_info[:2] <= (3, 13) or struct.calcsize("P") != 8:
            sys.exit("Run setup.cmd with 64-bit Python 3.11, 3.12 or 3.13 on PATH.")
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    imports = "import clip, scipy.spatial.transform, eval, torch; assert torch.version.cuda"
    probe = subprocess.run([PYTHON, "-c", imports], cwd=UPSTREAM, capture_output=True)
    if probe.returncode:
        pip = [PYTHON, "-m", "pip", "install", "--no-cache-dir"]
        subprocess.run([*pip, "torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "numpy<2.5", "Pillow<13",
                        "--index-url", "https://download.pytorch.org/whl/cu128"], check=True)
        subprocess.run([*pip, "-r", ROOT / "requirements-inference.txt"], check=True)
        subprocess.run([PYTHON, "-c", imports], cwd=UPSTREAM, check=True)
    subprocess.run([PYTHON, "-c", "import torch; torch.ones(1, device='cuda').sum().item(); "
                    "print('CUDA device:', torch.cuda.get_device_name())"], check=True)


def main():
    if os.name != "nt" or not shutil.which("git"):
        sys.exit("This installer requires Windows and Git on PATH.")
    prepare_upstream()
    prepare_environment()
    subprocess.run([PYTHON, ROOT / "tools" / "prepare_inference.py"], cwd=ROOT, check=True)
    print(r"Ready. Try: .\run.cmd mix --text-only")


if __name__ == "__main__":
    main()
