"""Build the released DataDoP per-shot DGCA cache with the July-compatible GenDoP codec."""
import csv
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import WEIGHT_ROOT

import clip
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "pilot1200"
sys.path.insert(0, str(PILOT / "aligned/scripts"))
from prepare_aligned import predict
from evaluate import WEIGHTS, build_model
from extract_features import atomic_numpy, trajectory

FIELDS = {"c2w": (30, 4, 4), "scale": (), "tokens": (300,), "steps": (29, 6), "motion": (3, 6),
          "h": (300, 1024), "logits": (300, 260), "visual": (512,), "text": (512,)}
BATCH = 8


def path_for(key):
    return ROOT / "features" / (key + ".npz")


def json_write(name, obj):
    path = ROOT / name
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_shot(key, preprocess):
    folder = ROOT / "shots" / key
    text = json.loads((folder / "caption.json").read_text(encoding="utf-8-sig"))["Movement"].strip()
    if not text:
        raise ValueError(f"empty Movement in {key}")
    with Image.open(folder / "rgb.png") as image:
        rgb = preprocess(image.convert("RGB"))
    geom = trajectory(json.loads((folder / "poses.json").read_text(encoding="utf-8-sig")))
    return key, text, rgb, geom


@torch.inference_mode()
def encode(samples, gen, vision):
    keys, captions, images, geometry = zip(*samples)
    captions = list(captions)
    q = torch.from_numpy(np.stack([x["tokens"] for x in geometry])).cuda() - 3
    with torch.autocast("cuda", dtype=torch.float16):
        visual = F.normalize(vision.encode_image(torch.stack(images).cuda()).float(), dim=-1)
        text = F.normalize(vision.encode_text(clip.tokenize(captions, truncate=True).cuda()).float(), dim=-1)
        h, raw = predict(gen, gen.encode_cond(captions)["cond_embeds"], q, 0)
        # adapter row q+3 stores the frozen July model's native logit at row q.
        logits = raw.index_select(-1, (torch.arange(260, device="cuda") - 3).remainder(260))
    arrays = [x.cpu().numpy() for x in (h.half(), logits.half(), visual, text)]
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError(f"Non-finite frozen features for {keys}")
    return [(key, dict(**g, **{n: a[i] for n, a in zip(("h", "logits", "visual", "text"), arrays)}))
            for i, (key, g) in enumerate(zip(keys, geometry))]


def save(pair):
    key, values = pair
    if any(values[n].shape != shape for n, shape in FIELDS.items()):
        raise ValueError("unexpected feature shapes: " + key)
    atomic_numpy(path_for(key), lambda f: np.savez(f, **values))


def check_pilot(batch):
    differences = {field: 0.0 for field in FIELDS}
    for key, fresh in batch:
        with np.load(PILOT / "aligned/features" / (key + ".npz")) as old:
            for n in FIELDS:
                a, b = fresh[n], old[n]
                assert a.dtype == b.dtype and a.shape == b.shape
                differences[n] = max(differences[n], float(np.max(np.abs(a.astype('float32') - b))))
                if n in ("h", "logits", "visual", "text"):
                    # A pilot vision batch can have different batch peers.
                    np.testing.assert_allclose(a, b, atol=0.02 if n in ("h", "logits") else 8e-4, rtol=0.005)
                else:
                    np.testing.assert_array_equal(a, b)
    return differences


def main():
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    ids = sorted((PILOT / "data/_index/valid.txt").read_text().split())
    assert len(ids) == len(set(ids)) == 28971
    with (PILOT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        pilot = [r["clip_id"] for r in csv.DictReader(f)]
    assert len(pilot) == 1200 and set(pilot) <= set(ids)
    # Existing pilot features are optional. A clean checkout recomputes every shot.
    pilot = [k for k in pilot if (PILOT / "aligned/features" / (k + ".npz")).is_file()]
    clip_file = WEIGHT_ROOT / "clip/ViT-B-32.pt"
    fingerprint = {}
    for name, path in (("GenDoP_text_motion", WEIGHTS), ("CLIP_ViT_B32", clip_file)):
        with path.open("rb") as f:
            fingerprint[name] = hashlib.file_digest(f, "sha256").hexdigest()
    expected_hash = {"GenDoP_text_motion": "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab",
                     "CLIP_ViT_B32": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"}
    assert fingerprint == {k: expected_hash[k] for k in fingerprint}
    print("Loading verified frozen weights", flush=True)
    gen = build_model(geometry_token_offset=0)
    vision, preprocess = clip.load(str(clip_file), device="cuda", jit=False)
    vision.requires_grad_(False).eval()
    audit = {"frozen_weights_sha256": fingerprint, "batch_size": BATCH, "expected": len(ids),
             "revision": "e726e57debb8675bbfdf0919e6f7edb79d98fec6",
             "pilot_equivalence_max_abs_first_8": check_pilot(encode([read_shot(k, preprocess) for k in pilot[:8]], gen, vision)) if pilot else None,
             "native_codec": "prefix q, target stored q+3, logit[q+3] = native_logit[q]"}
    print("Pilot parity", audit["pilot_equivalence_max_abs_first_8"], flush=True)
    for key in pilot:
        dest = path_for(key)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".npz.part")
            shutil.copyfile(PILOT / "aligned/features" / (key + ".npz"), temp)
            temp.replace(dest)
    pending = [k for k in ids if not path_for(k).is_file()]
    done = len(ids) - len(pending)
    problems = {}
    def report(state):
        audit.update(state=state, complete=done, pilot_reused=len(pilot), issues=problems,
                     elapsed_seconds=round(time.perf_counter()-t0, 2),
                     updated=datetime.now().astimezone().isoformat(timespec="seconds"))
        json_write("features_audit.json", audit)
        print(state, done, "/", len(ids), "issues", len(problems), flush=True)
    report("running")
    with ThreadPoolExecutor(4) as loader, ThreadPoolExecutor(2) as writer:
        for offset in range(0, len(pending), 64):
            queue = [(key, loader.submit(read_shot, key, preprocess)) for key in pending[offset:offset + 64]]
            chunk = []
            writes = []
            for key, future in queue:
                try:
                    chunk.append(future.result())
                except (OSError, ValueError, KeyError) as error:
                    problems[key] = str(error)
                    continue
                if len(chunk) == BATCH:
                    writes.extend(writer.submit(save, p) for p in encode(chunk, gen, vision))
                    chunk.clear()
            if chunk:
                writes.extend(writer.submit(save, p) for p in encode(chunk, gen, vision))
            for future in writes:
                future.result()
            done += len(writes)
            if offset % 512 == 0:
                report("running")
    present = {p.relative_to(ROOT / "features").as_posix()[:-4] for p in (ROOT / "features").glob("*/*.npz")}
    assert present == set(ids) - problems.keys()
    audit["file_bytes"] = sum(path_for(k).stat().st_size for k in present)
    report("complete" if done == len(ids) else "review_issues")
    if problems:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
