"""Read back every cached array and verify geometry, codec and pilot-file parity."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "pilot1200"
LAYOUT = {
    "c2w": ((30, 4, 4), "float32"), "scale": ((), "float32"), "tokens": ((300,), "int64"),
    "steps": ((29, 6), "float32"), "motion": ((3, 6), "float32"),
    "h": ((300, 1024), "float16"), "logits": ((300, 260), "float16"),
    "visual": ((512,), "float32"), "text": ((512,), "float32"),
}


def main(follow):
    t = time.perf_counter()
    keys = sorted((PILOT / "data/_index/valid.txt").read_text().split())
    with (PILOT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        pilot = {x["clip_id"] for x in csv.DictReader(f)}
    assert len(keys) == len(set(keys)) == 28971 and len(pilot) == 1200 and pilot <= set(keys)
    pilot = {k for k in pilot if (PILOT / "aligned/features" / (k + ".npz")).is_file()}
    max_norm_error = max_start_error = max_motion_error = 0.
    size = 0
    for i, k in enumerate(keys, start=1):
        path = ROOT / "features" / (k + ".npz")
        while follow and not path.exists():
            status = json.loads((ROOT / "features_audit.json").read_text(encoding="utf-8"))
            if status["state"] != "running" or k in status["issues"]:
                break
            time.sleep(2)
        size += path.stat().st_size
        with np.load(path, allow_pickle=False) as data:
            assert set(data.files) == LAYOUT.keys(), k
            small = {}
            for field, (shape, dtype) in LAYOUT.items():
                value = data[field]  # also reads and validates ZIP member CRC
                assert value.shape == shape and value.dtype == dtype and np.isfinite(value).all(), (k,field)
                if field not in ("h", "logits"):
                    small[field] = value
            norm_error = max(abs(float(np.linalg.norm(small[f])) - 1.) for f in ("visual", "text"))
            start_error = float(np.max(np.abs(small["c2w"][0] - np.eye(4))))
            segmented = np.array([p.mean(0) for p in np.array_split(small["steps"], 3)])
            motion_error = float(abs(segmented - small["motion"]).max())
            assert norm_error < 1e-4 and start_error < 1e-4 and motion_error < 1e-5, k
            assert small["tokens"].min() >= 3 and small["tokens"].max() <= 259 and small["scale"] > 0, k
            max_norm_error = max(max_norm_error, norm_error)
            max_start_error = max(max_start_error, start_error)
            max_motion_error = max(max_motion_error, motion_error)
        if k in pilot:
            with path.open("rb") as new, (PILOT / "aligned/features" / (k + ".npz")).open("rb") as old:
                assert hashlib.file_digest(new, "sha256").digest() == hashlib.file_digest(old, "sha256").digest(), k
        if i % 2500 == 0:
            print(i, "/", len(keys), flush=True)
    files = {p.relative_to(ROOT / "features").as_posix()[:-4] for p in (ROOT / "features").glob("*/*.npz")}
    assert files == set(keys)
    result = {"expected": len(keys), "complete_verified": len(keys), "total_bytes": size,
              "arrays": len(keys) * len(LAYOUT), "all_zip_members_read_crc_and_finite": True,
              "pilot_files_sha256_matched": len(pilot), "max_clip_norm_error": max_norm_error,
              "max_start_alignment_error": max_start_error, "max_motion_from_steps_error": max_motion_error,
              "audit_seconds": round(time.perf_counter()-t, 2)}
    temp = ROOT / "features_verify.json.part"
    temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temp.replace(ROOT / "features_verify.json")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true", help="Verify newly committed files while extraction is running.")
    main(parser.parse_args().follow)
