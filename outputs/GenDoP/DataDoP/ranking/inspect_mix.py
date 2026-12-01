"""Inspect one A shot, its training references and the mix selector on CPU."""
import argparse
import csv
import sys
from pathlib import Path


RANKING = Path(__file__).resolve().parent
GENDOP = RANKING.parents[1]
FULL = RANKING.parent / "training_full"
sys.path.insert(0, str(GENDOP / "pilot1200/scripts"))
sys.path.insert(0, str(FULL / "dgca_followup"))


def candidate_ids(clip_id):
    path = FULL / "data/train_references.csv"
    if not path.is_file():
        query, peers = references(clip_id)
        return query["clip_id"], [row["clip_id"] for row in peers]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        row = next((r for r in reader if clip_id is None or r["query"] == clip_id), None)
        if row is None:
            raise ValueError(f"No A query {clip_id!r} in {path.name}.")
        return row["query"], [row[name] for name in reader.fieldnames if name.startswith("rank_")]


def references(clip_id):
    import numpy as np

    data = FULL / "data"
    with (data / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    bank = [row for row in rows if row["split"] == "A"]
    if not bank:
        raise ValueError("The training manifest has no A shots.")
    clip_id = clip_id or bank[0]["clip_id"]
    query = next((i for i, row in enumerate(bank) if row["clip_id"] == clip_id), None)
    if query is None:
        raise ValueError(f"{clip_id} is not an A training shot in this manifest.")
    refs = np.load(data / "train_references.npy", mmap_mode="r", allow_pickle=False)
    if refs.ndim != 2 or refs.shape[0] != len(bank) or not refs.shape[1]:
        raise ValueError("Candidate index and A manifest do not match.")
    ids = refs[query]
    if (ids < 0).any() or (ids >= len(bank)).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid or repeated candidate in the selected row.")
    peers = [bank[i] for i in ids]
    if any(row["source_id"] == bank[query]["source_id"] for row in peers):
        raise ValueError("The candidate list contains the query source.")
    return bank[query], peers


def inspect(args):
    if args.index_only:
        query_id, peer_ids = candidate_ids(args.clip_id)
        print(f"A query: {query_id}  |  {len(peer_ids)} training references in CLIP retrieval order")
        for rank, peer_id in enumerate(peer_ids[:args.limit], 1):
            print(f"{rank:2d}. {peer_id}")
        return

    import numpy as np
    import torch
    from train_adapters import Selector
    from mix_weights import mix_demo_weights

    query, peers = references(args.clip_id)
    print(f"A query: {query['clip_id']}  |  {query['movement']}\nReferences: {len(peers)} cross-source A shots")
    checkpoint = args.selector or FULL / "dgca_followup/mix/training/round2/models/selector_training_only.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not {"state_dict", "mean", "std"}.issubset(state):
        raise ValueError(f"Expected a training selector with state_dict, mean and std in {checkpoint}")
    for key in ("mean", "std"):
        stats = state[key]
        if not isinstance(stats, torch.Tensor) or stats.shape not in ((3, 6), (1, 3, 6)) or not stats.isfinite().all():
            raise ValueError(f"Invalid selector motion {key} in {checkpoint}")
    if not (state["std"] > 0).all():
        raise ValueError(f"Selector motion std must be positive in {checkpoint}")
    model = Selector().eval()
    model.load_state_dict(state["state_dict"])
    # train_references uses A-local IDs; the ranking matrices use global IDs.
    indices = [int(row["global_index"]) for row in [query, *peers]]

    def features(name):
        matrix = np.load(RANKING / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        return torch.from_numpy(matrix[indices])

    text, image, raw = (features(name) for name in ("text_unit", "image_unit", "motion_phase"))
    motion = (raw - state["mean"]) / state["std"]
    with torch.inference_mode():
        # Only the candidates' motions enter the selector; the query motion is for display.
        softmax = model(text[:1], image[:1], text[None, 1:], image[None, 1:], motion[None, 1:])
        mixed = mix_demo_weights(softmax, selector_share=args.selector_share)[0]
        target = (mixed[:, None, None] * motion[1:]).sum(0)
    txt = text[1:] @ text[0]
    img = image[1:] @ image[0]
    similarity = (txt + img) * 0.5
    order = mixed.argsort(descending=True, stable=True).tolist() if args.order == "mix" else list(range(len(peers)))
    print(f"Selector: {checkpoint}\nSelector share: {args.selector_share:.1%}; "
          f"uniform weight before mixing: {1 / len(peers):.4%} per reference")
    print("CLIP rank | text cos | image cos | CLIP mean | softmax | mix weight | clip [source] / Movement")
    for i in order[:args.limit]:
        row = peers[i]
        print(f"{i + 1:9d} | {txt[i]:8.4f} | {img[i]:9.4f} | {similarity[i]:9.4f} | "
              f"{softmax[0, i]:7.3%} | {mixed[i]:10.3%} | {row['clip_id']} [{row['source_id']}]  {row['movement']}")
    # These are the 3x6 values used by the auxiliary loss, before expansion across tokens.
    print("\nA-standardized phase means [dx, dy, dz, rx, ry, rz], rows = early / middle / late")
    for label, value in (("Query reference", motion[0]), ("Equal-weight reference mean", motion[1:].mean(0)),
                         ("Mix auxiliary target (all references)", target)):
        print(f"{label}:\n{np.array2string(value.numpy(), precision=4, suppress_small=True)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_id", nargs="?", help="A shot ID from the local manifest (default: first A shot)")
    parser.add_argument("--index-only", action="store_true", help="Show the local candidate IDs in retrieval order")
    parser.add_argument("--selector", type=Path, help="Training-only selector with state_dict, mean and std")
    parser.add_argument("--selector-share", type=float, default=0.75,
                        help="Fraction of selector weighting. Use the value used in training (historical mix: 0.75)")
    parser.add_argument("--order", choices=("mix", "retrieval"), default="mix", help="Display order for scored references")
    parser.add_argument("--limit", type=int, help="Limit displayed rows; all references still contribute to the target")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.selector_share <= 1:
        parser.error("--selector-share must be between 0 and 1")
    try:
        inspect(args)
    except FileNotFoundError as exc:
        parser.error(f"Missing {exc.filename}. See outputs/GenDoP/README.md for bank preparation and selector training.")
    except ValueError as exc:
        parser.error(str(exc))
