"""Export a single DataDoP shot's cross-source ranking to CSV."""
import argparse
import csv
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def export(root, clip_id, output, limit, order):
    with (root / "clip_index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {row["clip_id"]: int(row["index"]) for row in rows}
    if clip_id not in lookup:
        raise ValueError(f"Unknown clip_id: {clip_id}")
    i = lookup[clip_id]
    def matrix(name):
        return np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    count = int(rows[i]["eligible_count"])
    retrieval = matrix("retrieval_ids")[i, :count].astype(np.int64)
    top = matrix("top_ids")[i]
    pool = min(count, top.size)
    ids = top[:pool].astype(np.int64)
    assert sorted(ids.tolist()) == sorted(retrieval[:pool].tolist())
    order_ids = np.concatenate((ids, retrieval[pool:])) if order == "dgca" else retrieval
    if limit is not None:
        order_ids = order_ids[:limit]
    rank_before = {int(key): rank for rank, key in enumerate(retrieval, 1)}
    rank_after = {int(key): rank for rank, key in enumerate(ids, 1)}
    top_scores = np.column_stack([matrix(k)[i, :pool] for k in
        ("top_text_cosine", "top_image_cosine", "top_similarity", "top_selector_logit")])
    text_unit, image_unit = matrix("text_unit"), matrix("image_unit")
    stream = output.open("w", encoding="utf-8-sig", newline="") if output else nullcontext(sys.stdout)
    with stream as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "query_id", "match_id", "source_id", "movement", "retrieval_rank",
                         "dgca_rank", "text_cosine", "image_cosine", "clip_similarity", "selector_logit"])
        for start in range(0, len(order_ids), 512):
            peers = order_ids[start:start + 512]
            text_scores = np.einsum("j,ij->i", text_unit[i], text_unit[peers])
            image_scores = np.einsum("j,ij->i", image_unit[i], image_unit[peers])
            for offset, peer in enumerate(peers):
                peer = int(peer)
                rr = rank_before[peer]
                dr = rank_after.get(peer, rr)
                if dr <= pool:
                    tx, im, si, lg = top_scores[dr - 1]
                    logits = f"{lg:.8f}"
                else:
                    tx, im = text_scores[offset], image_scores[offset]
                    si = (float(tx) + float(im)) / 2
                    logits = ""
                writer.writerow([start + offset + 1, clip_id, rows[peer]["clip_id"], rows[peer]["source_id"],
                                 rows[peer]["movement"], rr, dr, f"{tx:.8f}", f"{im:.8f}", f"{si:.8f}", logits])
    return len(order_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_id", help="Dataset ID, e.g. 1_1744/shot_0296")
    parser.add_argument("--output", type=Path, help="CSV path; with no --limit this exports the complete ranking.")
    parser.add_argument("--limit", type=int, help="Maximum matches. The default for terminal output is 10.")
    parser.add_argument("--order", choices=["dgca", "similarity"], default="dgca")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    limit = args.limit if args.limit is not None or args.output else 10
    try:
        n = export(args.root, args.clip_id, args.output, limit, args.order)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output:
        print(f"{n} matches exported to {args.output}")
