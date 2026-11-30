"""Paired, closed-book free rollout on DataDoP T; all trajectories precede scoring."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_paths import GENDOP_REPO, WEIGHT_ROOT

import numpy as np
import torch
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
GENDOP = GENDOP_REPO
WEIGHTS = WEIGHT_ROOT / "GenDoP/text_motion.safetensors"
OUT = ROOT / "evaluation"
METHODS = ("baseline", "plain", "uniform", "meta")
METRICS = ("position_ade", "rotation_deg", "position_fde", "final_rotation_deg")
SEED = 20261123
sys.path.insert(0, str(GENDOP))


def stable_seed(clip_id):
    return int.from_bytes(
        hashlib.sha256(f"{SEED}/{clip_id}".encode()).digest()[:4], "little"
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    tmp.replace(path)


def build_model(geometry_token_offset=3):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from core.models import LMM
    from core.options import config_defaults
    from core.utils import monkey_patch_transformers
    from safetensors.torch import load_file

    options = replace(
        config_defaults["ArAE"],
        resume=str(WEIGHTS),
        geometry_token_offset=geometry_token_offset,
        cond_mode="text",
        checkpointing=False,
    )
    model = LMM(options)
    model.load_state_dict(load_file(str(WEIGHTS)), strict=True)
    monkey_patch_transformers()
    return model.requires_grad_(False).eval().half().cuda()


@torch.inference_mode()
def rollout(model, captions, seeds, adapter=None, images=None):
    """Same decoder, KV cache, vocabulary masks, top-k and categorical sampler as GenDoP.

    Hugging Face starts generated input_ids at length zero when supplied inputs_embeds.
    Each row has its own CUDA RNG (shared across variants) regardless of batch order.
    """
    batch = len(seeds)
    rngs = [torch.Generator(device="cuda").manual_seed(seed) for seed in seeds]
    opt = model.opt
    length = 10 * opt.pose_length
    ids = torch.full((batch, 1), opt.bos_token_id, device="cuda", dtype=torch.long)
    output = torch.empty((batch, length + 1), device="cuda", dtype=torch.long)
    if adapter is not None:
        positions = torch.arange(length, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        condition = model.encode_cond(captions)["cond_embeds"]
        first = torch.cat((condition, model.mesh_decoder.model.embd(ids)), dim=1)
        cache = None
        for step in range(length + 1):
            if step == 0:
                result = model.mesh_decoder.model(inputs_embeds=first, use_cache=True)
            else:
                result = model.mesh_decoder.model(
                    input_ids=ids, past_key_values=cache, use_cache=True
                )
            cache = result.past_key_values
            hidden = result.last_hidden_state
            scores = model.mesh_decoder.lm_head(hidden)[:, -1, :].float()
            if adapter is not None and step < length:
                with torch.autocast("cuda", enabled=False):
                    delta = adapter(
                        hidden[:, -1:, :].float(), images, positions[step : step + 1]
                    )
                scores = scores + delta[:, 0, :].float()
            scores[:, :2] = -torch.inf
            if step % 10 != 1:
                scores[:, opt.eos_token_id] = -torch.inf
            cutoff = scores.topk(10, dim=1).values[:, -1:]
            probs = torch.softmax(
                scores.masked_fill(scores < cutoff, -torch.inf), dim=1
            )
            ids = torch.cat(
                [
                    torch.multinomial(row[None], 1, generator=g)
                    for row, g in zip(probs, rngs)
                ],
                dim=0,
            )
            output[:, step] = ids[:, 0]
    result = []
    for row in output.cpu().numpy():
        eos = np.flatnonzero(row == opt.eos_token_id)
        result.append(row[: eos[0] + 1] if len(eos) else row)
    return result


def reference_check(model):
    # Held outside the experiment. Failure blocks rollout rather than silently using a different sampler.
    example = read_json(GENDOP / "assets/examples/text_rgbd/case3_caption.json")[
        "Movement"
    ]
    seed = 173
    torch.manual_seed(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        official = np.asarray(model.generate([example])[0]) + 3
    actual = rollout(model, [example], [seed])[0]
    if not np.array_equal(official, actual):
        n = min(len(official), len(actual))
        diffs = np.flatnonzero(official[:n] != actual[:n])
        raise RuntimeError(
            f"Official generation mismatch at {diffs[:5]} (lengths {len(official)}, {len(actual)})."
        )
    return {
        "seed": seed,
        "example": "official text_rgbd/case3 Movement",
        "identical_tokens": len(actual),
    }


def decode(raw_ids):
    # Upstream eval.py discards the final slot after 301 sampling steps.
    if len(raw_ids) != 301 or np.any((raw_ids[:300] < 3) | (raw_ids[:300] > 259)):
        return None, "early_eos_or_nonnumeric"
    fields = (raw_ids[:300].astype(np.float64) - 3).reshape(30, 10)
    quat = fields[:, :4] / 128 - 1  # Official quaternion order is w,x,y,z.
    if np.any(np.linalg.norm(quat, axis=1) == 0):
        return None, "zero_quaternion"
    if (fields[:, 7:9] == 0).any():
        return None, "nonpositive_focal"
    poses = np.repeat(np.eye(4)[None], 30, axis=0)
    poses[:, :3, :3] = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    poses[:, :3, 3] = fields[:, 4:7] / 128 - 1
    return poses, "valid"


def canonical(poses, normalise_scale):
    poses = np.asarray(poses, dtype=np.float64)
    aligned = np.linalg.solve(poses[0], poses)
    if normalise_scale:
        aligned[:, :3, 3] /= np.linalg.norm(aligned[:, :3, 3], axis=1).max() + 1e-5
    return aligned


def geometry_metrics(pred, gt):
    pred = canonical(pred, False)
    gt = canonical(gt, True)
    distances = np.linalg.norm(pred[:, :3, 3] - gt[:, :3, 3], axis=1)
    rotations = Rotation.from_matrix(gt[:, :3, :3].transpose(0, 2, 1) @ pred[:, :3, :3])
    angles = np.rad2deg(rotations.magnitude())
    return dict(
        zip(
            METRICS,
            map(float, (distances.mean(), angles.mean(), distances[-1], angles[-1])),
        )
    )


def read_test():
    with (ROOT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = sorted(
            (r for r in csv.DictReader(file) if r["split"] == "T"),
            key=lambda r: r["clip_id"],
        )
    assert len(rows) == len({r["clip_id"] for r in rows}) == 200
    return rows


def traj_path(method, clip):
    return OUT / "rollouts" / method / (clip + ".npz")


def request_for(clip, need_image):
    caption = read_json(ROOT / "data/shots" / clip / "caption.json")["Movement"]
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError(f"Empty Movement for {clip}")
    image = None
    if need_image:
        image = np.load(ROOT / "queries" / (clip + ".npy"), allow_pickle=False).reshape(
            512
        )
        assert np.isfinite(image).all()
    return caption, image


def run_method(model, method, rows, batch_size):
    adapter = None
    ckpt_hash = "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab"
    if method != "baseline":
        from train_adapters import load_adapter

        path = ROOT / "models" / (method + ".pt")
        ckpt_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        adapter = load_adapter(path).requires_grad_(False).eval().cuda()
    pending = []
    for row in rows:
        dest = traj_path(method, row["clip_id"])
        if dest.exists():
            with np.load(dest, allow_pickle=False) as stored:
                if str(stored["checkpoint_sha256"]) == ckpt_hash and int(
                    stored["seed"]
                ) == stable_seed(row["clip_id"]):
                    continue
        pending.append(row["clip_id"])
    start = time.perf_counter()
    for i in range(0, len(pending), batch_size):
        clips = pending[i : i + batch_size]
        requests = [request_for(c, adapter is not None) for c in clips]
        seeds = [stable_seed(c) for c in clips]
        images = (
            None
            if adapter is None
            else torch.tensor(
                np.stack([v for _, v in requests]), device="cuda", dtype=torch.float32
            )
        )
        generated = rollout(model, [c for c, _ in requests], seeds, adapter, images)
        for clip, ids, seed in zip(clips, generated, seeds):
            dest = traj_path(method, clip)
            dest.parent.mkdir(parents=True, exist_ok=True)
            poses, reason = decode(ids)
            tmp = dest.with_name(dest.stem + ".tmp.npz")
            np.savez_compressed(
                tmp,
                raw_ids=ids.astype(np.int16),
                seed=seed,
                status=reason,
                checkpoint_sha256=ckpt_hash,
                normalized_c2w=(np.empty((0, 4, 4)) if poses is None else poses).astype(
                    np.float32
                ),
            )
            tmp.replace(dest)
        if i == 0 or (i // batch_size) % 4 == 0 or i + batch_size >= len(pending):
            print(
                f"{method}: {min(i + batch_size, len(pending))}/{len(pending)} in {time.perf_counter() - start:.1f}s",
                flush=True,
            )
    return {
        "new_rollouts": len(pending),
        "seconds": round(time.perf_counter() - start, 2),
        "checkpoint_sha256": ckpt_hash,
    }


def read_groundtruth(clip):
    frames = read_json(ROOT / "data/shots" / clip / "poses.json")["frames"]
    poses = np.array([f["transform_matrix"] for f in frames[:120:4]], dtype=np.float64)
    if poses.shape != (30, 4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"Invalid reference {clip}")
    return poses


def paired(left, right):
    valid = [k for k in left if left[k]["status"] == right[k]["status"] == "valid"]
    if not valid:
        return {"paired_valid": 0}
    srcs = np.array([left[k]["source_id"] for k in valid])
    labels, group = np.unique(srcs, return_inverse=True)
    counts = np.bincount(group)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(labels), size=(4000, len(labels)))
    denominator = counts[indices].sum(axis=1)
    statistics = {}
    for name in METRICS:
        differences = np.array([left[k][name] - right[k][name] for k in valid])
        sums = np.bincount(group, weights=differences)
        ci = np.quantile(sums[indices].sum(axis=1) / denominator, [0.025, 0.975])
        statistics[name] = {
            "mean_delta": float(differences.mean()),
            "source_cluster_95ci": ci.tolist(),
            "left_wins": int((differences < 0).sum()),
        }
    return {
        "paired_valid": len(valid),
        "paired_sources": len(labels),
        "metrics": statistics,
    }


def plot_pairs(scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path(os.environ.get("WINDIR", "/nonexistent")) / "Fonts/msyh.ttc"
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    left, right = scores["meta"], scores["baseline"]
    clips = [k for k in right if left[k]["status"] == right[k]["status"] == "valid"]
    if not clips:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), layout="constrained")
    for ax, metric, name in zip(
        axes, METRICS[:2], ("归一化位置误差 ADE", "平均朝向误差（度）")
    ):
        x = np.array([right[c][metric] for c in clips])
        y = np.array([left[c][metric] for c in clips])
        bound = max(np.max(x), np.max(y), 1e-5) * 1.04
        ax.plot([0, bound], [0, bound], color="#56626a", linewidth=1.0, zorder=1)
        ax.scatter(x, y, s=20, color="#166c89", alpha=0.52, edgecolors="none", zorder=2)
        ax.set(
            xlim=(0, bound),
            ylim=(0, bound),
            aspect="equal",
            xlabel="原始 GenDoP",
            ylabel="示范反馈适配器",
        )
        ax.set_title(
            f"{name}\n适配器误差更小  {np.count_nonzero(y < x)} / {len(clips)}",
            loc="left",
            fontsize=11,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.16)
    fig.suptitle("脱库生成的逐镜头比较", fontsize=15)
    fig.savefig(OUT / "paired_results.png", dpi=180)
    plt.close(fig)


def summarize(rows, methods):
    scores = {}
    for method in methods:
        data = {}
        for row in rows:
            clip = row["clip_id"]
            p = traj_path(method, clip)
            with np.load(p, allow_pickle=False) as raw:
                fields = dict(
                    method=method,
                    clip_id=clip,
                    source_id=row["source_id"],
                    seed=int(raw["seed"]),
                    status=str(raw["status"]),
                )
                if fields["status"] == "valid":
                    fields.update(
                        geometry_metrics(raw["normalized_c2w"], read_groundtruth(clip))
                    )
                data[clip] = fields
        scores[method] = data
    with (OUT / "per_clip.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("method", "clip_id", "source_id", "seed", "status", *METRICS),
        )
        writer.writeheader()
        for results in scores.values():
            writer.writerows(results.values())
    result = {
        "n_test": len(rows),
        "n_sources": len({r["source_id"] for r in rows}),
        "metric_convention": "30 key poses. Each trajectory is aligned to its own first camera. GT translations use its max displacement + 1e-5; prediction uses the model's normalized translation channels directly. Angles are SO(3) degrees. Means over valid clips; invalids and common sample counts separately reported. All deltas are left minus right, lower is better.",
        "methods": {},
        "paired": {},
    }
    for name, data in scores.items():
        valid = [r for r in data.values() if r["status"] == "valid"]
        reasons = {}
        for r in data.values():
            reasons[r["status"]] = reasons.get(r["status"], 0) + 1
        result["methods"][name] = {
            "valid": len(valid),
            "invalid_rate": 1 - len(valid) / len(rows),
            "status_counts": reasons,
            "mean": {
                m: (float(np.mean([v[m] for v in valid])) if valid else None)
                for m in METRICS
            },
        }
    for left, right in [
        ("plain", "baseline"),
        ("uniform", "baseline"),
        ("meta", "baseline"),
        ("meta", "plain"),
        ("meta", "uniform"),
        ("uniform", "plain"),
    ]:
        if left in scores and right in scores:
            result["paired"][f"{left}-{right}"] = paired(scores[left], scores[right])
    save_json(OUT / "summary.json", result)
    if "meta" in scores and "baseline" in scores:
        plot_pairs(scores)
    print(json.dumps(result["methods"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        model = build_model()
        validation = reference_check(model)
        print("Official reference:", validation, flush=True)
        save_json(OUT / "sampler_check.json", validation)
        if args.check_only:
            return
    rows = read_test()
    if not args.summarize_only:
        for method in args.methods:
            timing = run_method(model, method, rows, args.batch_size)
            timing.update(method=method, batch_size=args.batch_size)
            with (OUT / "run_times.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(timing) + "\n")
    summarize(rows, args.methods)


if __name__ == "__main__":
    main()
