"""Bind the existing KL training operators to the full, source-disjoint experiment."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from pair_data import partition

ROOT = Path(__file__).resolve().parents[1] / "kl_full"


@lru_cache(maxsize=1)
def full_splits():
    train, feedback, validation = partition()
    groups = [{r["source_id"] for r in rows} for rows in (train, feedback, validation)]
    if tuple(map(len, (train, feedback, validation))) != (19314, 3508, 1321):
        raise ValueError("Unexpected full training or validation cohort")
    if any(group & other for i, group in enumerate(groups) for other in groups[:i]):
        raise ValueError("Sources cross full training, feedback or validation partitions")
    return train, train, feedback, validation


def configure_full(study):
    _, train, feedback, validation = full_splits()
    def membership(rows):
        return hashlib.sha256("\n".join(r["clip_id"] for r in rows).encode()).hexdigest()
    cohorts = dict(train=train, feedback=feedback, validation=validation)
    protocol = dict(arm="K2", manifest_sha256=study.SPLIT_SHA, seed=study.SEED,
                    shots={key:len(rows) for key, rows in cohorts.items()},
                    membership_sha256={key:membership(rows) for key, rows in cohorts.items()},
                    training_start="fresh external network initialization", backbone="frozen GenDoP",
                    candidates=32, demo_weights=[0.75, 0.25], phase_count=3,
                    strength=0.5, mean_translation_kl=study.LAMBDA,
                    warm_epochs=10, self_generated_rounds=2, outer_feedback="original mix",
                    validation_roots=[20261124011, 20261124012, 20261124013],
                    evaluator_root_for_paper_metrics=20261124011,
                    metric_tolerances_vs_baseline=dict(f1=0.005, coverage=0.005, clatr_clip=0.5, clatr_fid_relative=0.05))
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Different full-run protocol in destination")
    else:
        study.write_record(path, protocol)
    # The existing coefficient builder resolves its training rows through study.splits().
    study.direction_scores.cache_clear()
    study.ROOT = ROOT
    study.splits = full_splits
