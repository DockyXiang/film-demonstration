"""Trace released native IDs on A, then cache features with July numerical embeddings."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ALIGNED = Path(__file__).resolve().parents[1]
PILOT = ALIGNED.parent
sys.path.insert(0, str(PILOT / "scripts"))
from evaluate import build_model
from extract_features import atomic_numpy

MANIFEST_HASH = "08376a40462ca8a14add7f1a2a1d1f2db591054c95448cbc0c28d08cdfa76142"
T = 300


def get_batch(rows):
    captions, targets = [], []
    for row in rows:
        key = row["clip_id"]
        cap = (PILOT / "data/shots" / key / "caption.json").read_text(encoding="utf-8-sig")
        captions.append(json.loads(cap)["Movement"])
        with np.load(PILOT / "features" / (key + ".npz")) as old:
            targets.append(old["tokens"])
    return captions, torch.from_numpy(np.stack(targets)).cuda() - 3


def predict(gen, cond, q, offset):
    bos = torch.full_like(q[:, :1], gen.opt.bos_token_id)
    prefix = torch.cat([bos, q[:, :-1] + offset], dim=1)
    embeds = torch.cat([cond, gen.mesh_decoder.model.embd(prefix)], dim=1)
    h = gen.mesh_decoder.model(inputs_embeds=embeds, use_cache=False).last_hidden_state[:, cond.size(1):]
    return h, gen.mesh_decoder.lm_head(h)


@torch.inference_mode()
def audit(gen, rows):
    rows = [r for r in rows if r["split"] == "A"]
    assert len(rows) == 800
    sums = np.zeros((4, 4), dtype=np.float64)
    by_pose = np.zeros((4, 30), dtype=np.float64)
    first_argmax = []
    best = np.zeros(4, dtype=int)
    lo_bins = 0
    with torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(rows), 8):
            captions, q = get_batch(rows[i:i+8])
            lo_bins += int((q <= 2).sum())
            cond = gen.encode_cond(captions)["cond_embeds"]
            diagonal = []
            for prefix_shift in range(4):
                _, logits = predict(gen, cond, q, prefix_shift)
                logp = F.log_softmax(logits.float(), dim=-1)
                if prefix_shift == 0:
                    first_argmax.extend(logits[:, 0].argmax(-1).cpu().tolist())
                for label_shift in range(4):
                    nll = -logp.gather(-1, (q+label_shift).unsqueeze(-1)).squeeze(-1)
                    sums[prefix_shift, label_shift] += nll.sum().item()
                    if prefix_shift == label_shift:
                        by_pose[prefix_shift] += nll.reshape(-1, 30, 10).sum((0, 2)).cpu().numpy()
                        diagonal.append(nll.mean(1).cpu().numpy())
            best += np.bincount(np.argmin(np.stack(diagonal), axis=0), minlength=4)
    result = {"split": "A", "n": len(rows), "tokens_per_clip": T, "offsets": [0, 1, 2, 3],
              "ce_rows_prefix_columns_target": (sums/(len(rows)*T)).tolist(),
              "mean_ce_by_pose_for_matching_offsets": (by_pose/(len(rows)*10)).tolist(),
              "clips_best_matching_offset": best.tolist(), "first_output_argmax_histogram":
                  {str(x):first_argmax.count(x) for x in sorted(set(first_argmax))},
              "numeric_bins_0_1_2_in_a": lo_bins,
              "checkpoint_sha256": "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab"}
    p=PILOT/"token_audit/native_ids_A800.json"
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("native ID evidence",result["ce_rows_prefix_columns_target"],best.tolist(),result["first_output_argmax_histogram"],flush=True)


@torch.inference_mode()
def cache(gen, rows):
    # Keep the existing adapter API: external ID q+3 resolves to native row q.
    # The wrapped head permutes ALL logits, making external CE identical to July native CE.
    all_native = torch.arange(260, device="cuda")
    external_to_native = (all_native - 3).remainder(260)
    assert torch.equal(external_to_native[3:], torch.arange(257, device="cuda"))
    with torch.autocast("cuda",dtype=torch.float16):
        for i in range(0,len(rows),8):
            batch = rows[i:i+8]
            caps, q = get_batch(batch)
            cond = gen.encode_cond(caps)["cond_embeds"]
            h, raw = predict(gen,cond,q,0)
            permuted = raw.index_select(-1, external_to_native)
            if i == 0:
                raw_nll = F.cross_entropy(raw.float().flatten(0,1),q.flatten(),reduction="none")
                ext_nll = F.cross_entropy(permuted.float().flatten(0,1),(q+3).flatten(),reduction="none")
                torch.testing.assert_close(raw_nll,ext_nll,atol=8e-6,rtol=1e-5)
                assert torch.equal(raw[:,:,:257],permuted[:,:,3:])
            hs, scores = h.to(torch.float16).cpu().numpy(), permuted.half().cpu().numpy()
            for j,row in enumerate(batch):
                key=row["clip_id"]
                with np.load(PILOT/"features"/(key+".npz")) as old:
                    other={k:old[k] for k in old.files if k not in ("h","logits")}
                dest = ALIGNED/"features"/(key+".npz")
                atomic_numpy(dest,lambda f:np.savez(f,h=hs[j],logits=scores[j],**other))
            if i%200==0 or i+8>=len(rows):
                print("cached aligned",min(i+8,len(rows)),"/",len(rows),flush=True)
    (ALIGNED/"data").mkdir(parents=True,exist_ok=True)
    shutil.copyfile(PILOT/"data/manifest.csv", ALIGNED/"data/manifest.csv")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("audit","cache","both"))
    args=ap.parse_args()
    manifest=PILOT/"data/manifest.csv"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==MANIFEST_HASH
    with manifest.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    gen=build_model()
    if args.action in ("audit","both"):
        audit(gen,rows)
    if args.action in ("cache","both"):
        cache(gen,rows)
