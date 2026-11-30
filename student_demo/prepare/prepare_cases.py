"""Build the portable feedback subset and its text-only, source-disjoint CLIP neighbors."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import zipfile

import numpy as np

DEMO = Path(__file__).resolve().parents[1]
PROJECT = DEMO.parent
DATA = PROJECT / "outputs/GenDoP/DataDoP"
WEIGHTS = Path(os.environ.get("FILM_DEMO_WEIGHTS", PROJECT / "weights"))
MANIFEST_SHA = "096c9c7def4412a1a3a8f7eed39e0966d7e1a6cc8700ec779c9919450f606959"
SEED = 20261130
PHASES = ("start_rest", "end_rest")
DIRECTION = re.compile(r"\b(?:forwards?|backwards?|left(?:wards?)?|right(?:wards?)?|up(?:wards?)?|down(?:wards?)?|ascend\w*|descend\w*)\b")
REST = re.compile(r"\b(?:static|stationary|motionless|still|stops?|halts?|pauses?)\b")
EXCLUDE = re.compile(r"\b(?:yaw\w*|pan(?:s|ning)?|rotat\w*|roll(?:s|ing)?|pitch\w*|tilt\w*|zoom\w*|orbit\w*|arc\w*|circle\w*|diagonal\w*|without|never|not|no|again|resum\w*|before|after|until|except|while|reverse\w*)\b")


def classify(text):
    text = text.lower()
    directions, pauses = list(DIRECTION.finditer(text)), list(REST.finditer(text))
    if len(directions) != 1 or len(pauses) != 1 or EXCLUDE.search(text):
        return None
    return "start_rest" if pauses[0].start() < directions[0].start() else "end_rest"


def reference_seed(clip_id, repeat):
    key = f"paired-win-baseline-v1/{repeat}/{clip_id}".encode()
    bits = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return (1 << 62) | (bits & ((1 << 62) - 1))


def cohort(manifest_path):
    if manifest_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(manifest_path) as archive:
            manifest = archive.read("data/manifest.csv")
    else:
        manifest = manifest_path.read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    if digest != MANIFEST_SHA:
        print("Manifest differs from the historical file. The selected shots may differ.")
    rows = list(csv.DictReader(io.StringIO(manifest.decode("utf-8-sig"))))
    bank = [r for r in rows if r["split"] == "A"]
    b = [r for r in rows if r["split"] == "B"]
    sources = {r["source_id"] for r in b}
    def source_key(source):
        return hashlib.sha256(("paired-win-B-v1/" + source).encode()).digest()
    heldout = set(sorted(sources, key=source_key)[:len(sources) // 3])
    feedback = [r for r in b if r["source_id"] not in heldout]
    assert (len(bank), len(feedback)) == (19314, 3508)
    rng = random.Random(SEED)
    rng.shuffle(feedback)
    chosen, sources_used, captions_used = [], set(), set()
    counts = Counter()
    for row in feedback:
        caption = row["movement"]
        phase = classify(caption)
        if phase and counts[phase] < 12 and row["source_id"] not in sources_used and caption not in captions_used:
            chosen.append(dict(clip_id=row["clip_id"], source_id=row["source_id"], caption=caption,
                               phase=phase, seeds=[reference_seed(row["clip_id"], j) for j in range(3)]))
            counts[phase] += 1
            sources_used.add(row["source_id"])
            captions_used.add(caption)
    assert counts == {"start_rest": 12, "end_rest": 12}
    assert sources_used.isdisjoint(r["source_id"] for r in bank)
    return chosen, bank, digest


def camera_feature(shots, clip_id):
    frames = json.loads((shots / clip_id / "poses.json").read_text(encoding="utf-8-sig"))["frames"]
    assert len(frames) == 120
    p = np.asarray([f["transform_matrix"] for f in frames[::4]], dtype=np.float64)
    p = np.linalg.inv(p[0]) @ p
    p[:, :3, 3] /= np.linalg.norm(p[:, :3, 3], axis=1).max() + 1e-5
    assert p.shape == (30, 4, 4) and np.isfinite(p).all()
    return p.astype(np.float32)


def text_ranking(queries, bank, weights):
    import clip
    import torch

    captions = sorted(set([r["movement"] for r in bank] + [q["caption"] for q in queries]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, _ = clip.load(str(weights), device=device, jit=False)
    encoder.eval()
    features = []
    with torch.inference_mode():
        for i in range(0, len(captions), 128):
            tokens = clip.tokenize(captions[i:i+128], truncate=True).to(device)
            x = encoder.encode_text(tokens)
            features.append(torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy())
    vectors = np.concatenate(features)
    lookup = {caption: i for i, caption in enumerate(captions)}
    qv = vectors[[lookup[q["caption"]] for q in queries]]
    bankv = vectors[[lookup[r["movement"]] for r in bank]]
    scores = qv @ bankv.T
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "training_full/data/manifest.csv",
                        help="Experiment manifest.csv or a historical training-input archive")
    parser.add_argument("--shots", type=Path, default=DATA / "shots")
    parser.add_argument("--clip-weights", type=Path, default=WEIGHTS / "clip/ViT-B-32.pt")
    parser.add_argument("--out", type=Path, default=DEMO / "data/cases.json")
    args = parser.parse_args()
    chosen, bank, digest = cohort(args.manifest)
    scores = text_ranking(chosen, bank, args.clip_weights)
    for query, similarity in zip(chosen, scores):
        query["reference"] = camera_feature(args.shots, query["clip_id"]).tolist()
        same_source = [r["source_id"] == query["source_id"] for r in bank]
        similarity[same_source] = -np.inf
        ranked = np.argsort(-similarity, kind="stable")[:32]
        query["candidates"] = []
        for idx in ranked:
            row = bank[idx]
            phase = classify(row["movement"])
            progress = None
            if phase:
                pos = camera_feature(args.shots, row["clip_id"])[:, :3, 3].astype(np.float64)
                dist = np.r_[0., np.linalg.norm(np.diff(pos, axis=0), axis=1).cumsum()]
                if dist[-1] > 1e-8:
                    progress = (dist / dist[-1]).tolist()
            query["candidates"].append(dict(clip_id=row["clip_id"], source_id=row["source_id"],
                                            caption=row["movement"], score=float(similarity[idx]),
                                            phase=phase, progress=progress))
    protocol = dict(split="Fixed mix source split: A 19314; B feedback 3508; evaluation subset 24 distinct sources and captions, balanced 12 per phase. B validation 1321 untouched.",
                    sample_seed=SEED, manifest_sha256=digest,
                    retrieval="CLIP ViT-B/32 cosine, Movement caption only, over all source-disjoint A rows; ties keep manifest row order. Original mix ranked combined text and image; this pilot uses text only.",
                    reference="History cache c2w: original DataDoP 120 frames subsampled [0:120:4], inverse first camera frame applied; translations divided by max excursion from the start +1e-5, then float32.",
                    seed_protocol="Historical feedback paired-win-baseline-v1 seed namespace with SHA256, 3 repeats per shot.",
                    candidate_curve="30 normalized cumulative translation-distance points; null for ambiguous caption or degenerate distance. Select first same-order candidate with valid curve.",
                    phase="First resting then moving: start_rest; moving then resting: end_rest. One translation direction and one rest expression; exclude rotation, repetition, negation and ambiguous temporal inversions. No B trajectories used to select clips or neighbors.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(protocol=protocol,cases=chosen), ensure_ascii=False, allow_nan=False, separators=(",",":")), encoding="utf-8")
    print("Saved",len(chosen),"cases,",sum(any(c["phase"] == q["phase"] and c["progress"] for c in q["candidates"]) for q in chosen),"covered")


if __name__ == "__main__":
    main()
