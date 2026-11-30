"""Fixed, source-disjoint development split for the paired trajectory experiment."""
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
SPLIT_SHA = "096c9c7def4412a1a3a8f7eed39e0966d7e1a6cc8700ec779c9919450f606959"


def partition():
    manifest = FULL / "data/manifest.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != SPLIT_SHA:
        raise ValueError("Original source split has changed")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    a = [r for r in rows if r["split"] == "A"]
    b = [r for r in rows if r["split"] == "B"]
    sources = {r["source_id"] for r in b}
    if (len(a), len(b), len(sources)) != (19314, 4829, 309):
        raise ValueError("Unexpected A/B membership")
    def source_key(source):
        return hashlib.sha256(("paired-win-B-v1/" + source).encode()).digest()
    validation = set(sorted(sources, key=source_key)[:len(sources)//3])
    fit = [r for r in b if r["source_id"] not in validation]
    held = [r for r in b if r["source_id"] in validation]
    return a, fit, held


def baseline_costs():
    from baselines import load_costs
    return load_costs()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(FULL))
    import warmup
    a, fit, held = partition()
    print(f"Warm training on {len(a)} shots, feedback on {len(fit)}, holding out {len(held)}", flush=True)
    warmup.fit("selector", feedback_global_ids=[int(r["index"]) for r in fit], output_dir=HERE / "warmup")
