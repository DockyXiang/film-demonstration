"""Replay round two up to its first outer update and check the B-to-selector derivative."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent.parent
sys.path.insert(0, str(PILOT / "closedloop/scripts"))
import train_closedloop as t


def main():
    rnd = 2
    torch.manual_seed(t.SEED + rnd)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    initial = t.ROOT / "round1/models"
    logged = json.loads((t.ROOT / "round2/training.json").read_text())["updates"]
    groups = t.get_groups()
    refs = t.reference_ids(groups["A"])
    bank = t.Bank(groups["A"], t.ALIGNED / "features")
    fingerprint = t.file_hash(initial / "meta.pt")
    sampled = {s:t.SampledBank(groups[s], rnd, s, fingerprint) for s in ("A","B")}
    adapter = t.load_adapter(initial / "meta.pt").train().cuda()
    selector = t.Selector().train().cuda()
    sel = torch.load(initial / "selector_training_only.pt", map_location="cpu", weights_only=True)
    selector.load_state_dict(sel["state_dict"])
    learner = torch.optim.SGD(adapter.parameters(), lr=t.LR, momentum=.9, weight_decay=1e-4, foreach=False)
    optimizer = torch.optim.AdamW(selector.parameters(), lr=t.SELECTOR_LR)
    opt_state = torch.load(initial / "optimizers.pt", weights_only=True, map_location="cpu")
    learner.load_state_dict(opt_state["adapter"])
    optimizer.load_state_dict(opt_state["selector"])
    text, image = [bank.data[k].cuda() for k in ("text","visual")]
    motion = ((bank.data["motion"]-sel["mean"])/sel["std"]).cuda()
    batches = {s:torch.randperm(len(groups[s]),generator=torch.Generator().manual_seed(t.SEED+100*rnd+i)).split(t.ROUND_BATCH)
               for i,s in enumerate(("A","B"))}
    theta = tuple(adapter.parameters())
    phi = dict(selector.named_parameters())
    pos = torch.arange(300, device="cuda")
    replay = []
    for step, ids in enumerate(batches["A"][:4], 1):
        a = sampled["A"].batch(ids)
        labelled = bank.learner_batch(ids,"cuda")
        ix = ids.cuda()
        nbr = refs[ix]
        inputs = text[ix],image[ix],text[nbr],image[nbr],motion[nbr]

        def inner(params, coeff):
            delta, hint = adapter.predict(a["h"], a["visual"], pos)
            policy = t.actor(a, delta)
            teacher = t.ce(labelled["logits"], adapter(labelled["h"], labelled["visual"], pos), labelled["tokens"])
            weights = functional_call(selector, params, inputs)
            target = (weights[...,None,None] * motion[nbr]).sum(1)[:,pos//100,:]
            errors = F.smooth_l1_loss(hint, target, reduction="none").mean(-1)
            aux = (errors*a["mask"]).sum()/a["mask"].sum()
            return t.ACTOR_WEIGHT*policy+t.TEACHER_WEIGHT*teacher+coeff*aux, (policy,teacher,aux)

        loss, pieces = inner(phi, t.HINT_WEIGHT)
        values = [x.detach().item() for x in pieces]
        archive = [logged[step-1][k] for k in ("actor","anchor_ce","auxiliary")]
        np.testing.assert_allclose(values, archive, atol=4e-7)
        replay.append(values)
        if step < 4:
            learner.zero_grad(set_to_none=True)
            loss.backward()
            learner.step()
    bid = batches["B"][0]
    b = sampled["B"].batch(bid)

    def outer(params, coeff, higher=False):
        value, _ = inner(params, coeff)
        gradients = torch.autograd.grad(value, theta, create_graph=higher)
        fast = t.virtual_sgd(adapter, gradients, learner)
        result = functional_call(adapter, fast, (b["h"], b["visual"], pos))
        return t.actor(b, result)

    base = outer(phi, t.HINT_WEIGHT, True)
    gradients = torch.autograd.grad(base, tuple(phi.values()))
    norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt().item()
    np.testing.assert_allclose(base.item(), logged[3]["outer_actor"], atol=4e-7)
    np.testing.assert_allclose(norm, logged[3]["selector_gradient"], rtol=1e-5)
    result = dict(round=rnd, step=4, a=[groups["A"][i]["clip_id"] for i in ids],
                  b=[groups["B"][i]["clip_id"] for i in bid], a_advantages=a["adv"].tolist(), b_advantages=b["adv"].tolist(),
                  replay_first_four_A_loss_components=replay,
                  B_surrogate=base.item(), selector_norm=norm, saved_log_norm=logged[3]["selector_gradient"])
    zero = outer(phi,0,True)
    zero_grads = torch.autograd.grad(zero, tuple(phi.values()))
    zeronorm = torch.stack([g.square().sum() for g in zero_grads]).sum().sqrt().item()
    assert zeronorm == 0
    result["selector_norm_at_zero_aux_weight"] = zeronorm
    directions = dict(zip(phi, [g / norm for g in gradients]))
    rows = []
    for eps in (.01,.02,.04,.08):
        def moved(sign):
            return {k:p.detach()+sign*eps*directions[k] for k,p in phi.items()}
        minus = outer(moved(-1), t.HINT_WEIGHT).item()
        plus = outer(moved(1), t.HINT_WEIGHT).item()
        numeric = (plus-minus)/(2*eps)
        rows.append(dict(epsilon=eps, plus=plus, minus=minus, central_derivative=numeric,
                         relative_difference=abs(numeric/norm-1)))
    assert all(r["minus"] < base < r["plus"] for r in rows)
    result["finite_difference_along_unit_autograd_gradient"] = rows
    before = selector(*inputs).detach()
    for p,g in zip(phi.values(),gradients):
        p.grad = g
    optimizer.step()
    after = selector(*inputs).detach()
    result["same_batch_after_actual_AdamW_step"] = dict(
        B_surrogate=outer(phi,t.HINT_WEIGHT).item(), largest_candidate_weight_change=(after-before).abs().max().item(),
        weights_before=before.cpu().tolist(), weights_after=after.cpu().tolist())
    (HERE/"outer.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "same_batch_after_actual_AdamW_step"}))
    print("actual step:",result["same_batch_after_actual_AdamW_step"]["B_surrogate"],
          result["same_batch_after_actual_AdamW_step"]["largest_candidate_weight_change"])


if __name__ == "__main__":
    main()
