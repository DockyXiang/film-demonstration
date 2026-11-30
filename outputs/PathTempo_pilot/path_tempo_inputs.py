"""Local inputs shared by the Path–Tempo research experiments."""
import csv
import os
from pathlib import Path


GEN = Path(__file__).resolve().parent.parent / "GenDoP"
DATADOP = Path(os.environ.get("FILM_DEMO_DATADOP", GEN / "DataDoP"))
SHOTS = DATADOP / "shots"
MANIFEST = Path(os.environ.get("PATH_TEMPO_MANIFEST", DATADOP / "training_full/data/manifest.csv"))
WEIGHTS = Path(os.environ.get("FILM_DEMO_WEIGHTS", GEN.parents[1] / "weights"))
CLIP_WEIGHTS = WEIGHTS / "clip/ViT-B-32.pt"


def read_manifest():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))
