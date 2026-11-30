"""Rank every eligible cross-source demonstration and rerank a local pool with DGCA."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


OUT = Path(__file__).resolve().parent
DATA = OUT.parent
PILOT = DATA.parent / "pilot1200"
INDEX = PILOT / "data/_index"
WEIGHTS = PILOT / "closedloop/models/selector_training_only.pt"
sys.path.insert(0, str(PILOT / "scripts"))
from train_adapters import Selector

POOL = 32
BLOCK = 96
PAD = 65535


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def captions(key):
    return json.loads((DATA / "shots" / key / "caption.json").read_text(encoding="utf-8-sig"))["Movement"]


def write_index():
    ids = sorted((INDEX / "valid.txt").read_text(encoding="utf-8").split())
    assert len(ids) == len(set(ids)) == 28971
    source_by_key = {r["ClipID"]: r["YouTubeID"].strip() for r in read_csv(INDEX / "metadata.csv") if r["YouTubeID"].strip()}
    directory_sources = defaultdict(set)
    for key, source in source_by_key.items():
        directory_sources[key.split("/")[0]].add(source)
    assert all(len(sources) == 1 for sources in directory_sources.values())
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (key, movement) in enumerate(zip(ids, pool.map(captions, ids))):
            directory = key.split("/")[0]
            if key in source_by_key:
                source, kind = source_by_key[key], "youtube"
            elif directory in directory_sources:
                source, kind = next(iter(directory_sources[directory])), "youtube_from_directory"
            else:
                source, kind = "datadop:" + directory, "release_directory"
            if not isinstance(movement, str) or not movement.strip():
                raise ValueError(f"Missing Movement for {key}")
            rows.append(dict(index=i, clip_id=key, source_id=source, source_kind=kind, movement=movement))
    sizes = Counter(row["source_id"] for row in rows)
    for row in rows:
        row["eligible_count"] = len(rows) - sizes[row["source_id"]]
    save_csv(OUT / "clip_index.csv", rows[0].keys(), rows)
    return rows


def read_feature(task):
    folder, key = task
    with np.load(folder / (key + ".npz"), allow_pickle=False) as features:
        return tuple(features[k].astype(np.float32) for k in ("text", "visual", "motion"))


def vectors(keys, folder):
    values = [np.empty((len(keys), *shape), dtype=np.float32) for shape in ((512,), (512,), (3, 6))]
    # Bound outstanding file handles and futures for the large directory.
    with ThreadPoolExecutor(max_workers=5) as pool:
        for begin in range(0, len(keys), 512):
            for i, features in enumerate(pool.map(read_feature, [(folder, k) for k in keys[begin:begin+512]]), begin):
                for dest, item in zip(values, features):
                    if item.shape != dest.shape[1:] or not np.isfinite(item).all():
                        raise ValueError(f"Invalid shape or embedding value at {keys[i]}")
                    dest[i] = item
            if begin % 4096 == 0:
                print("vectors", min(begin+512, len(keys)), "/", len(keys), flush=True)
    txt, img, motion = [torch.from_numpy(v) for v in values]
    for data in (txt, img):
        assert torch.all(data.norm(dim=-1) > 1e-7)
    return F.normalize(txt), F.normalize(img), motion


def selector_model(motion):
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = Selector().eval()
    model.load_state_dict(state["state_dict"], strict=True)
    return model, (motion - state["mean"]) / state["std"]


@torch.inference_mode()
def compute_block(start, end, text, image, motion, source, model):
    # Use the same two dot products and equal weighting as pilot cross_source_references.
    txt = text[start:end] @ text.T
    img = image[start:end] @ image.T
    same_source = source[start:end, None] == source[None, :]
    similarity = ((txt + img) * .5).masked_fill_(same_source, -torch.inf)
    rank = torch.argsort(similarity, dim=1, descending=True, stable=True)
    row_counts = (~same_source).sum(1)
    if model is None:
        rank.masked_fill_(torch.arange(len(source))[None, :] >= row_counts[:, None], PAD)
        return rank, {}
    k = min(POOL, int(row_counts.max()))
    # Invalid shortlist slots are masked below; no ineligible slot can receive a saved rank.
    shortlist = rank[:, :k]
    logits = model.net(torch.cat((
        text[start:end, None, :] * text[shortlist] * 512,
        image[start:end, None, :] * image[shortlist] * 512,
        motion[shortlist].flatten(-2)), dim=-1)).squeeze(-1)
    slot = torch.arange(k)[None, :]
    logits.masked_fill_(slot >= row_counts[:, None], -torch.inf)
    order = torch.argsort(logits, dim=1, descending=True, stable=True)
    top = shortlist.gather(1, order)
    out = dict(ids=top, retrieval_rank=order + 1, text_cosine=txt.gather(1, top),
               image_cosine=img.gather(1, top), similarity=similarity.gather(1, top),
               selector_logit=logits.gather(1, order))
    invalid_top = slot >= row_counts[:, None]
    for name, data in out.items():
        data.masked_fill_(invalid_top, PAD if name == "ids" else 0 if name == "retrieval_rank" else float("nan"))
    rank.masked_fill_(torch.arange(len(source))[None, :] >= row_counts[:, None], PAD)
    return rank, out


def check_pilot():
    rows = sorted((r for r in read_csv(PILOT / "data/manifest.csv") if r["split"] == "A"), key=lambda r:r["clip_id"])
    keys = [r["clip_id"] for r in rows]
    ids = {k:i for i,k in enumerate(keys)}
    known = read_csv(PILOT / "aligned/train_logs/train_references.csv")
    assert [r["query"] for r in known] == keys
    expected = np.asarray([[ids[r[f"rank_{i}"]] for i in range(1,9)] for r in known])
    text, image, motion = vectors(keys, PILOT / "aligned/features")
    model, motion = selector_model(motion)
    source = torch.tensor(np.unique([r["source_id"] for r in rows], return_inverse=True)[1])
    parts, max_error = [], 0.
    with torch.inference_mode():
        for i in range(0, len(rows), BLOCK):
            end = min(i+BLOCK, len(rows))
            rank, top = compute_block(i, end, text, image, motion, source, model)
            parts.append(rank[:, :8].numpy())
            j = rank[:, :POOL]
            legacy = model(text[i:end], image[i:end], text[j], image[j], motion[j])
            mapped = legacy.gather(1, top["retrieval_rank"]-1)
            expected_p = top["selector_logit"].softmax(1)
            max_error = max(max_error, (mapped-expected_p).abs().max().item())
            assert torch.equal(torch.argsort(legacy, descending=True, stable=True),top["retrieval_rank"]-1)
    actual = np.concatenate(parts)
    if not np.array_equal(actual, expected):
        bad = np.where(np.any(actual != expected, axis=1))[0]
        raise ValueError(f"Pilot Top-8 did not reproduce for {len(bad)} queries: {bad[:15]}")
    assert max_error < 2e-6
    save_json(OUT / "pilot_check.json", dict(queries=len(rows), matching_top8_entries=int(actual.size),
        max_selector_softmax_difference=max_error, selector_sha256=digest(WEIGHTS)))
    print("Reproduced",actual.size,"pilot candidate positions and native selector ordering.",flush=True)


def best_rows(rows, arrays):
    for i, r in enumerate(rows):
        j = int(arrays["ids"][i,0])
        initial_slot = np.flatnonzero(arrays["retrieval_rank"][i] == 1).item()
        initial_id = int(arrays["ids"][i,initial_slot])
        yield dict(query_id=r["clip_id"], query_source=r["source_id"], query_movement=r["movement"],
                   match_id=rows[j]["clip_id"], match_source=rows[j]["source_id"], match_movement=rows[j]["movement"],
                   initial_rank=int(arrays["retrieval_rank"][i,0]),
                   text_cosine=f'{arrays["text_cosine"][i,0]:.8f}', image_cosine=f'{arrays["image_cosine"][i,0]:.8f}',
                   similarity=f'{arrays["similarity"][i,0]:.8f}', selector_logit=f'{arrays["selector_logit"][i,0]:.8f}',
                   clip_top1_id=rows[initial_id]["clip_id"], clip_top1_movement=rows[initial_id]["movement"],
                   clip_top1_similarity=f'{arrays["similarity"][i,initial_slot]:.8f}')


def write_best_csv(path, rows, arrays):
    records = best_rows(rows, arrays)
    first = next(records)
    save_csv(path, first.keys(), chain([first], records))


def refresh_best_csv():
    rows = read_csv(OUT / "clip_index.csv")
    arrays = {p.stem[4:]: np.load(p, mmap_mode="r") for p in OUT.glob("top_*.npy")}
    write_best_csv(OUT / "best_matches.csv", rows, arrays)


def rank_all(retrieval_only=False):
    if not (OUT / "clip_index.csv").exists():
        write_index()
    rows = read_csv(OUT / "clip_index.csv")
    keys = [r["clip_id"] for r in rows]
    expected_keys = sorted((INDEX/"valid.txt").read_text().split())
    assert keys == expected_keys and all(int(r["index"])==i for i,r in enumerate(rows))
    start = time.perf_counter()
    source_names, numeric_sources = np.unique([r["source_id"] for r in rows], return_inverse=True)
    text, image, motion = vectors(keys, DATA / "features")
    n = len(rows)
    source = torch.from_numpy(numeric_sources)
    counts = np.array([int(r["eligible_count"]) for r in rows])
    np.testing.assert_array_equal(counts, n - np.bincount(numeric_sources)[numeric_sources])
    assert 0 < counts.min() and n < PAD
    temp_folder = OUT / "_staging"
    temp_folder.mkdir(exist_ok=True)
    np.save(temp_folder / "text_unit.npy", text.numpy(), allow_pickle=False)
    np.save(temp_folder / "image_unit.npy", image.numpy(), allow_pickle=False)
    np.save(temp_folder / "motion_phase.npy", motion.numpy(), allow_pickle=False)
    model, scaled_motion = (None, None) if retrieval_only else selector_model(motion)
    full_ids = np.lib.format.open_memmap(temp_folder/"retrieval_ids.npy", mode="w+", dtype="uint16", shape=(n,n))
    fields = ("ids","retrieval_rank","text_cosine","image_cosine","similarity","selector_logit")
    arrays = {f: np.empty((n,POOL), dtype="uint16" if f in fields[:2] else "float32") for f in fields}
    for i in range(0, n, BLOCK):
        end = min(i+BLOCK,n)
        rank, top = compute_block(i, end, text, image, scaled_motion, source, model)
        full_ids[i:end] = rank.numpy()
        for name, data in top.items():
            arrays[name][i:end] = data.numpy()
        if i % (10 * BLOCK) == 0:
            print("ranked",end,"/",n,flush=True)
    full_ids.flush()
    del full_ids
    if retrieval_only:
        for name in ("retrieval_ids", "text_unit", "image_unit", "motion_phase"):
            (temp_folder / (name + ".npy")).replace(OUT / (name + ".npy"))
        return
    for name, array in arrays.items():
        np.save(temp_folder/("top_" + name + ".npy"),array,allow_pickle=False)

    # Verify the written dense index row by row, including eligibility, duplicates, padding,
    # and the permutation connecting first-stage and second-stage results.
    stored = np.load(temp_folder/"retrieval_ids.npy", mmap_mode="r")
    for i, c in enumerate(counts):
        r = stored[i,:c]
        assert np.all(r < n) and not np.any(numeric_sources[r] == numeric_sources[i])
        assert np.bincount(r, minlength=n).max() == 1 and np.all(stored[i,c:] == PAD)
        k = min(POOL,c)
        np.testing.assert_array_equal(r[arrays["retrieval_rank"][i,:k]-1],arrays["ids"][i,:k])
        assert np.all(np.diff(arrays["selector_logit"][i,:k]) <= 0)
        assert np.isfinite(arrays["selector_logit"][i,:k]).all()
    # Dot products checked using independent row-vector arithmetic on actual saved candidates.
    for i in np.linspace(0,n-1,17,dtype=int):
        ids = stored[i,:counts[i]].astype(np.int64)
        eval_s = ((text[ids] * text[i]).sum(1) + (image[ids] * image[i]).sum(1)) * .5
        assert float(torch.diff(eval_s).max()) <= 2e-6
        ids = arrays["ids"][i,:min(POOL,counts[i])].astype(np.int64)
        np.testing.assert_allclose((text[ids] * text[i]).sum(1), arrays["text_cosine"][i,:len(ids)], atol=2e-6)
        np.testing.assert_allclose((image[ids] * image[i]).sum(1), arrays["image_cosine"][i,:len(ids)], atol=2e-6)
    # The final row slice also holds the Windows mapping open.
    del r, stored
    write_best_csv(temp_folder/"best_matches.csv", rows, arrays)
    for file in temp_folder.iterdir():
        file.replace(OUT / file.name)
    temp_folder.rmdir()
    unique, used = np.unique(arrays["ids"][:,0],return_counts=True)
    save_json(OUT / "ranking_audit.json", dict(shots=n, sources=len(source_names), eligible_directed_pairs=int(counts.sum()),
        minimum_candidates=int(counts.min()), maximum_candidates=int(counts.max()), pool_size=POOL,
        rows_verified=n, used_as_top1=int(len(unique)), max_times_as_top1=int(used.max()),
        selector_top1_was_clip_top1=int((arrays["retrieval_rank"][:,0]==1).sum()),
        selector_top1_initial_rank_median=float(np.median(arrays["retrieval_rank"][:,0])),
        ranking="All eligible cross-source candidates sorted by 0.5 text cosine + 0.5 image cosine. First 32 reranked by the DGCA selector logit, preserving retrieval order on ties. Remaining ranks follow the original retrieval order.",
        source_kinds=dict(Counter(r["source_kind"] for r in rows)), index_sha256=digest(OUT/"clip_index.csv"),
        selector_sha256=digest(WEIGHTS), seconds=time.perf_counter()-start))
    print("All rankings verified and published.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("index", "retrieve", "check-pilot", "rank", "best-csv"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    {"index": write_index, "retrieve": lambda: rank_all(retrieval_only=True), "check-pilot": check_pilot, "rank": rank_all, "best-csv": refresh_best_csv}[args.action]()
