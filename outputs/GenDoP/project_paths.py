"""Locations of external code and user-supplied model files."""
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENDOP_REPO = Path(os.environ.get("GENDOP_REPO", PROJECT_ROOT / "external/GenDoP")).resolve()
WEIGHT_ROOT = Path(os.environ.get("FILM_DEMO_WEIGHTS", PROJECT_ROOT / "weights")).resolve()
MIX_CHECKPOINT = WEIGHT_ROOT / "mix/half.pt"
if not MIX_CHECKPOINT.is_file():
    MIX_CHECKPOINT = PROJECT_ROOT / "weights/mix/half.pt"
