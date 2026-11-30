"""Measure reference-token NLL after true and freely sampled prefixes on the same shots."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ALIGNED = Path(__file__).resolve().parents[1]
PILOT = ALIGNED.parent
sys.path.insert(0, str(PILOT / "scripts"))
from evaluate import build_model, save_json
from train_adapters import load_adapter


def phase_nll(logits, labels):
    losses = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none")
    return losses.reshape(-1, 3, 100).mean(2).cpu().numpy()


def stats(parts):
    values = np.concatenate(parts).astype(np.float64)
    return dict(clips=len(values), overall=values.mean().item(), by_third=values.mean(0).tolist())


def cached(rows):
    models = {name: load_adapter(ALIGNED / "models" / (name + ".pt")) for name in ("plain", "uniform", "meta")}
    result = {}
    for split in ("A", "B", "T"):
        clips = [r["clip_id"] for r in rows if r["split"] == split]
        scores = {name: [] for name in ["baseline", *models]}
        for i in range(0, len(clips), 8):
            fields = {k: [] for k in ("tokens", "h", "logits", "visual")}
            for key in clips[i:i+8]:
                with np.load(ALIGNED / "features" / (key + ".npz")) as pack:
                    for k in fields:
                        fields[k].append(pack[k])
            h, logits, visual = (torch.from_numpy(np.stack(fields[k])).float() for k in ("h", "logits", "visual"))
            labels = torch.from_numpy(np.stack(fields["tokens"])).long()
            scores["baseline"].append(phase_nll(logits, labels))
            for name, model in models.items():
                scores[name].append(phase_nll(logits + model(h, visual, torch.arange(300)), labels))
        result[split] = {name: stats(v) for name, v in scores.items()}
    return result


def compare_prefixes(rows, directory, aligned, output_directory):
    # Both input histories predict the same untouched reference labels. No sampling
    # masks or truncation are applied to CE, just as in the training objective.
    net = build_model()
    models = {"baseline": None, "meta": load_adapter((ALIGNED if aligned else PILOT) / "models/meta.pt").cuda()}
    samples = []
    field = "native_ids" if aligned else "raw_ids"
    for row in rows:
        if row["split"] != "T":
            continue
        key = row["clip_id"]
        with np.load(PILOT / "features" / (key + ".npz")) as d:
            label = d["tokens"].astype(np.int64) - (3 if aligned else 0)
            visual = d["visual"]
        with (PILOT / "data/shots" / key / "caption.json").open(encoding="utf-8-sig") as f:
            prompt = json.load(f)["Movement"]
        generated = {}
        for name in models:
            with np.load(directory / "rollouts" / name / (key + ".npz")) as d:
                generated[name] = d[field][:300].astype(np.int64)
        if all(v.shape == (300,) for v in generated.values()):
            samples.append((key, prompt, label, visual, generated))
    assert len(samples) > 0
    phase = {name: {"true": [], "sampled": []} for name in models}
    rows_out = []
    positions = torch.arange(300, device="cuda")
    for i in range(0, len(samples), 8):
        batch = samples[i:i+8]
        labels = torch.tensor(np.stack([r[2] for r in batch]), device="cuda")
        images = torch.tensor(np.stack([r[3] for r in batch]), device="cuda", dtype=torch.float32)
        bos = torch.full_like(labels[:, :1], net.opt.bos_token_id)
        with torch.autocast("cuda", dtype=torch.float16):
            cond = net.encode_cond([r[1] for r in batch])["cond_embeds"]
            for source in ("true", "baseline", "meta"):
                prefix = labels if source == "true" else torch.tensor(np.stack([r[4][source] for r in batch]), device="cuda")
                ids = torch.cat([bos, prefix[:, :-1]], dim=1)
                embeddings = torch.cat([cond, net.mesh_decoder.model.embd(ids)], dim=1)
                hidden = net.mesh_decoder.model(inputs_embeds=embeddings, use_cache=False).last_hidden_state[:, cond.size(1):]
                logits = net.mesh_decoder.lm_head(hidden).float()
                for name, adapter in models.items():
                    if source not in ("true", name):
                        continue
                    history = "true" if source == "true" else "sampled"
                    scores = logits
                    if adapter is not None:
                        with torch.autocast("cuda", enabled=False):
                            delta = adapter(hidden.float(), images, positions)
                        scores = logits + (torch.roll(delta, shifts=-3, dims=-1) if aligned else delta)
                    batch_nll = phase_nll(scores, labels)
                    phase[name][history].append(batch_nll)
                    for j, item in enumerate(batch):
                        rows_out.append((item[0], name, history, *map(float, batch_nll[j])))
    with (output_directory / "prefix_nll_per_clip.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "model", "prefix", "poses_1_10", "poses_11_20", "poses_21_30"])
        writer.writerows(rows_out)
    return {"split":"T", "eligible_shots":len(samples), "attempted":200,
            "criterion":"at least 300 returned native IDs for both variants; full 260-class CE on the same reference tokens",
            "stats":{name:{key:stats(vals) for key, vals in histories.items()} for name, histories in phase.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("teacher", "july-prefixes", "december-prefixes"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    with (ALIGNED / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with torch.inference_mode():
        if args.action == "teacher":
            result = cached(rows)
            path = ALIGNED / "teacher_forced.json"
        else:
            july = args.action == "july-prefixes"
            folder = ALIGNED / "historical_eval" if july else PILOT / "evaluation"
            out = folder if july else ALIGNED / "previous_protocol_diagnostic"
            out.mkdir(exist_ok=True)
            result = compare_prefixes(rows, folder, july, out)
            path = out / "prefix_nll.json"
        save_json(path, result)
        print(json.dumps(result.get("T", result), indent=2))
