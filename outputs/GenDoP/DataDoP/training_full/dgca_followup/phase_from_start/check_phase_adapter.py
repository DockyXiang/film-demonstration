"""Exercise both phase policies on real teacher and sampled GenDoP prefixes."""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from phase_adapter import Adapter, PhaseAdapter, load_phase_adapter, phase_loss, save_phase_adapter

OUT = Path(__file__).resolve().parent
FOLLOW = OUT.parent
FULL = FOLLOW.parent
DATA = FULL.parent


def check_sequence(model, hidden, image):
    pos = torch.arange(hidden.size(1))
    full = model.predict_with_phase(hidden, image, pos)
    single = [model.predict_with_phase(hidden[:, i:i+1], image, pos[i:i+1]) for i in range(len(pos))]
    for output, parts in zip(full, zip(*single), strict=True):
        torch.testing.assert_close(output, torch.cat(parts, dim=1), rtol=2e-5, atol=3e-6)
    return float((full[2] - torch.cat([x[2] for x in single], dim=1)).abs().max())


def check(live_rollout):
    torch.set_num_threads(2)
    torch.manual_seed(20261126)
    keys = json.loads((FOLLOW / "paired3_pilot/cohort.json").read_text())["A"][:2]
    with (FULL / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "A"]
    by_id = {r["clip_id"]: i for i, r in enumerate(rows)}
    indexes = [by_id[k] for k in keys]
    phase = torch.from_numpy(np.load(FOLLOW / "event_targets/phases.npy", mmap_mode="r")[indexes]).long()
    fields = {k: [] for k in ("h", "visual", "tokens", "logits", "sample_h")}
    for key in keys:
        with np.load(DATA / "features" / (key+".npz"), allow_pickle=False) as d:
            for k in ("h", "visual", "tokens", "logits"):
                fields[k].append(d[k])
        with np.load(FOLLOW / "paired3_pilot/samples/A" / key / "rep0.npz", allow_pickle=False) as d:
            fields["sample_h"].append(d["h"])
    fields = {k:torch.from_numpy(np.stack(v)) for k,v in fields.items()}
    h, image, pos = fields["h"], fields["visual"], torch.arange(300)
    model = PhaseAdapter()
    fixed = PhaseAdapter(learned_phase=False)
    opt = torch.optim.SGD(model.parameters(), lr=.02)
    # Fit two actual A shots briefly so all supervised and readout paths are observable.
    for _ in range(3):
        delta, _, logits = model.predict_with_phase(h,image,pos)
        loss = F.cross_entropy((fields["logits"] + delta).flatten(0,1),fields["tokens"].long().flatten())
        loss = loss + phase_loss(logits,phase)
        opt.zero_grad()
        loss.backward()
        opt.step()
    fixed.load_state_dict(model.state_dict())
    metrics = {}
    for arm in (fixed, model):
        delta, _, logits = arm.predict_with_phase(h,image,pos)
        grad = torch.autograd.grad(delta.square().mean(),arm.phase_head.weight,allow_unused=True,retain_graph=True)[0]
        route_norm = 0. if grad is None else grad.norm().item()
        supervised = torch.autograd.grad(phase_loss(logits,phase),arm.phase_head.weight)[0]
        assert supervised.norm() > 0 and (route_norm > 0) == arm.learned_phase
        with torch.no_grad():
            features = arm.token_features(h,image,pos)
            raw = arm.correction(torch.cat((features,arm.hint(features)),dim=-1))
            torch.testing.assert_close(delta, F.pad(.5*raw,(3,0)), rtol=0, atol=0)
            assert torch.all(arm.phase_probabilities(h,image,pos).sum(-1).sub(1).abs() < 2e-6)
            teacher_err = check_sequence(arm,h,image)
            sampled_err = check_sequence(arm,fields["sample_h"],image)
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "adapter.pt"
                save_phase_adapter(dest,arm)
                loaded=load_phase_adapter(dest)
                torch.testing.assert_close(loaded(h,image,pos),delta,rtol=0,atol=0)
        metrics["learned" if arm.learned_phase else "fixed"] = dict(
            phase_ce_gradient=supervised.norm().item(), generation_to_head_gradient=route_norm,
            teacher_batched_vs_step_phase_logit_max_abs=teacher_err,
            sampled_batched_vs_step_phase_logit_max_abs=sampled_err)
    legacy = Adapter()
    legacy.load_state_dict({k: v for k,v in fixed.state_dict().items() if k in legacy.state_dict()})
    with torch.no_grad():
        torch.testing.assert_close(fixed(h,image,pos), .5*legacy(h,image,pos), rtol=0, atol=0)
    metrics.update(shots=keys, paired_arms_parameter_count=sum(p.numel() for p in model.parameters()),
                   added_parameters=sum(p.numel() for p in model.phase_head.parameters()),
                   exact_strength_and_checkpoint_reload=True, fixed_arm_matches_half_legacy=True)
    if live_rollout:
        sys.path.insert(0,str(FOLLOW))
        import calibrate_strengths as cal
        backbone=cal.ev.july.old.build_model(geometry_token_offset=0)
        adapted=model.eval().requires_grad_(False).cuda()
        captions=[rows[i]["movement"] for i in indexes]
        seeds=[cal.refs.reference_seed(k,0) for k in keys]
        native=cal.ev.july.rollout(backbone,captions,seeds,"july",adapted,image.cuda())
        cached=cal.cl.sampling.collect(backbone,adapted,list(zip(captions,image.numpy())),seeds)
        for generated, collected in zip(native,cached["native_ids"], strict=True):
            eos=np.flatnonzero(collected==backbone.opt.eos_token_id)
            end=int(eos[0])+1 if eos.size else len(collected)
            np.testing.assert_array_equal(generated, collected[:end])
        metrics["real_rollout_vs_collect_exact_token_lengths"]=[len(g) for g in native]
    print(json.dumps(metrics,indent=2))
    (OUT/"adapter_checks.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", action="store_true")
    check(parser.parse_args().rollout)
