"""Natural-caption pilot. Predict normalized translation progress from text, on a given path."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from path_tempo_inputs import SHOTS, read_manifest


HERE = Path(__file__).resolve().parent
DIRECTION = re.compile(r"\b(forwards?|backwards?|left|right|upwards?|downwards?|up|down)\b")
REST = re.compile(r"\b(static|stationary|motionless|still|stops?|halts?|pauses?)\b")
OMIT = re.compile(r"\b(yaw\w*|pan(?:s|ning)?|rotat\w*|roll(?:s|ing)?|pitch\w*|tilt\w*|without|never|not|no|again|resum\w*|before|after|until|except)\b")
TIME = np.linspace(0, 1, 101)
KNOTS = np.linspace(0, 1, 13)
ARC_GRID = np.linspace(0, 1, 129)
UNSEEN = {("forward", "start"), ("backward", "end")}
WIDTH = 256
SEED = 7394


def classify(caption):
    motion = list(DIRECTION.finditer(caption))
    rest = list(REST.finditer(caption))
    if len(motion) != 1 or len(rest) != 1 or OMIT.search(caption):
        return None
    direction = motion[0][1].removesuffix("s")
    direction = {"up": "upward", "down": "downward"}.get(direction, direction)
    return direction, "start" if rest[0].start() < motion[0].start() else "end"


def words(caption):
    return re.findall(r"[a-z]+|[0-9]+", DIRECTION.sub("movementdirection", caption.lower()))


def text_features(caption):
    tokens = words(caption)
    bag = tokens + [" ".join(pair) for pair in zip(tokens, tokens[1:])]
    bag += [f"{min(2, 3*i//len(tokens))}/{w}" for i, w in enumerate(tokens)]
    vector = np.zeros(WIDTH)
    for term in bag:
        h = hashlib.blake2b(term.encode(), digest_size=4).digest()
        vector[int.from_bytes(h, "little") % WIDTH] += 1
    return vector / max(np.linalg.norm(vector), 1)


def shot(row):
    frames = json.loads((SHOTS / row["clip_id"] / "poses.json").read_bytes())["frames"]
    if len(frames) < 30:
        return None
    xyz = np.array([f["transform_matrix"] for f in frames], dtype=float)[:, :3, 3]
    if not np.isfinite(xyz).all():
        return None
    xyz -= xyz[0].copy()
    distance = np.r_[0, np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
    if distance[-1] < 1e-3 or np.linalg.norm(xyz, axis=1).max() < 1e-3:
        return None
    progress = distance / distance[-1]
    keep = np.r_[True, np.diff(progress) > 0]
    spatial = np.column_stack([np.interp(ARC_GRID, progress[keep], c[keep]) for c in xyz.T])
    real = np.interp(TIME, np.linspace(0, 1, len(progress)), progress)
    return dict(truth=real, path=spatial, length=distance[-1])


def choose(rows, split, limit, excluded_sources, excluded_templates):
    candidates = [r for r in rows if r["split"] == split]
    random.Random(SEED).shuffle(candidates)
    counts = Counter()
    selected = []
    sources = set(excluded_sources)
    templates = set(excluded_templates)
    for row in candidates:
        cap = row["movement"].strip().lower()
        cls = classify(cap)
        if cls is None or (cls in UNSEEN) != (split == "B"):
            continue
        direction, phase = cls
        key = " ".join(words(cap))
        if counts[phase] >= limit or row["source_id"] in sources or key in templates:
            continue
        data = shot(row)
        if data is None:
            continue
        selected.append(dict(**data, clip=row["clip_id"], source=row["source_id"], caption=cap,
                             template=key, phase=phase, direction=direction))
        sources.add(row["source_id"])
        if split == "B":
            templates.add(key)
        counts[phase] += 1
        if min(counts["start"], counts["end"]) >= limit:
            break
    return selected


def to_curve(interior):
    knots = np.r_[0, np.maximum.accumulate(np.clip(interior, 0, 1)), 1]
    return np.interp(TIME, KNOTS, knots)


def on_path(path, curve):
    return np.stack([np.interp(curve, ARC_GRID, c) for c in path.T], axis=1)


def event_time(curve, phase):
    # First crossing of 5% (departure) or 95% (arrival); proxies for the end/start of a rest.
    threshold = 0.05 if phase == "start" else 0.95
    index = np.searchsorted(curve, threshold)
    return float(np.interp(threshold, curve[index-1:index+1], TIME[index-1:index+1]))


def main():
    rows = read_manifest()
    test = choose(rows, "B", 24, set(), set())
    train = choose(rows, "A", 120, {s["source"] for s in test}, {s["template"] for s in test})
    assert {s["source"] for s in train}.isdisjoint(s["source"] for s in test)
    assert {s["template"] for s in train}.isdisjoint(s["template"] for s in test)
    assert len({s["source"] for s in test}) == len(test)
    train_combos = {(s["direction"], s["phase"]) for s in train}
    assert train_combos.isdisjoint(UNSEEN) and len({s["direction"] for s in train}) == 6

    y = np.array([np.interp(KNOTS[1:-1], TIME, s["truth"]) for s in train])
    x = np.stack([text_features(s["caption"]) for s in train])
    xbar, ybar = x.mean(axis=0), y.mean(axis=0)
    centered = x - xbar
    coef = np.linalg.solve(centered.T @ centered + np.eye(WIDTH), centered.T @ (y-ybar))
    conditional = {phase: y[[s["phase"] == phase for s in train]].mean(axis=0) for phase in ("start", "end")}

    def learned(cap):
        return to_curve(ybar + (text_features(cap) - xbar) @ coef)

    examples = []
    for s in test:
        curves = dict(no_text=to_curve(ybar), order_rule=to_curve(conditional[s["phase"]]),
                      learned_text=learned(s["caption"]))
        truth_xyz = on_path(s["path"], s["truth"])
        scores = {}
        for name, pred in curves.items():
            generated = on_path(s["path"], pred)
            scores[name] = dict(curve_mae=float(np.abs(pred-s["truth"]).mean()),
                                event_error=abs(event_time(pred, s["phase"]) - event_time(s["truth"], s["phase"])),
                                endpoint_gap=float(np.linalg.norm(generated[-1]-s["path"][-1])),
                                position_mae_over_length=float(np.linalg.norm(generated-truth_xyz, axis=1).mean()/s["length"]))
        examples.append(dict(clip=s["clip"], source=s["source"], caption=s["caption"], direction=s["direction"],
                             phase=s["phase"], scores=scores, observed=s["truth"].tolist(),
                             predictions={k:v.tolist() for k,v in curves.items()}))
    methods = examples[0]["scores"]
    mean = {name:{metric:float(np.mean([e["scores"][name][metric] for e in examples]))
                  for metric in methods[name]} for name in methods}
    delta = np.array([e["scores"]["learned_text"]["curve_mae"]-e["scores"]["order_rule"]["curve_mae"] for e in examples])
    # Paired resampling by distinct source, stratified by the two held-out combinations.
    rng = np.random.default_rng(SEED)
    draws = []
    for phase in ("start","end"):
        data = delta[[e["phase"]==phase for e in examples]]
        draws.append(rng.choice(data, (4000,len(data)), replace=True))
    ci = np.quantile(np.concatenate(draws, axis=1).mean(axis=1), [.025,.975])
    # Minimal edits, identical supplied spatial path for both captions in each pair.
    pairs = [
        ("the camera is stationary at first, then moves {}.", "the camera moves {} at first, then is stationary."),
        ("the camera stays still and then moves {}.", "the camera moves {} and then stays still."),
        ("the shot opens with a static camera, which subsequently travels {}.", "the shot opens with the camera travelling {}, and it subsequently becomes static."),
        ("the camera pauses for a moment, then moves {}.", "the camera moves {} for a moment, then pauses."),
    ]
    evidence = []
    for direction in ("forward","backward"):
        path = next(s["path"] for s in test if s["direction"]==direction)
        for a,b in pairs:
            cap_a, cap_b = a.format(direction), b.format(direction)
            ca, cb = learned(cap_a), learned(cap_b)
            evidence.append(dict(captions=[cap_a,cap_b], half_progress=[ca[50],cb[50]],
                                 same_endpoint=bool(np.array_equal(on_path(path,ca)[-1],on_path(path,cb)[-1]))))
    # Same rest order, only change duration. Direction words are masked, so use one geometry.
    duration_edits = []
    for template in [
        "the camera is stationary for {}, then moves forward.",
        "the camera pauses for {} and then travels forward.",
        "the camera moves forward for {}, then stays still.",
        "the camera travels forward for {} and then pauses.",
    ]:
        a, b = template.format("a brief moment"), template.format("most of the shot")
        # Short initial rest -> earlier departure; short initial motion -> earlier arrival.
        phase = classify(a)[1]
        ta, tb = event_time(learned(a), phase), event_time(learned(b), phase)
        duration_edits.append(dict(short=a, long=b, onset_or_arrival_times=[ta,tb], earlier_for_short=bool(ta<tb)))
    result = dict(train=len(train), test=len(test), train_clip_ids=[s["clip"] for s in train],
                  train_combinations={f"{d}/{p}":sum((s["direction"],s["phase"])==(d,p) for s in train) for d,p in sorted(train_combos)},
                  test_counts=dict(Counter(s["phase"] for s in test)), parameters=(WIDTH+1)*11,
                  unit="curve error is fraction of total progress; event error fraction of shot duration; event is the 5% or 95% crossing",
                  mean=mean, learned_beat_rule=int((delta < 0).sum()), delta_ci=ci.tolist(),
                  paired_edits=evidence, duration_edits=duration_edits, examples=examples)
    (HERE/"learn_stop_results.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in {"train_clip_ids","examples","paired_edits","duration_edits"}},indent=2))
    print("paired edits (two directions, with direction masked):", [e["half_progress"] for e in evidence[:4]])


if __name__ == "__main__":
    main()
