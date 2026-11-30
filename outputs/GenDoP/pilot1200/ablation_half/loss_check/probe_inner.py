"""Replay closed-loop round 2 in memory and audit subloss gradients to the adapter."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1]
sys.path.insert(0, str(PILOT / "closedloop/scripts"))
import train_closedloop as c


def terms(adapter, sampled, teacher, pos, target):
    correction, hint = adapter.predict(sampled["h"], sampled["visual"], pos)
    a = c.actor(sampled, correction)
    t = c.ce(teacher["logits"], adapter(teacher["h"], teacher["visual"], pos), teacher["tokens"])
    error = F.smooth_l1_loss(hint, target, reduction="none").mean(-1)
    h = (error * sampled["mask"]).sum() / sampled["mask"].sum()
    return a, t, h


def flat_grad(loss, parameters):
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().reshape(-1)
                      for g, p in zip(grads, parameters)])


@torch.no_grad()
def check_perturbation(adapter, sampled, teacher, pos, target, directions, weights):
    epsilon = 0.001
    base = terms(adapter, sampled, teacher, pos, target)
    results = {}
    for i, (tag, grad, weight) in enumerate(zip(("actor", "ce", "hint"), directions, weights)):
        direction = grad / grad.norm()
        values = []
        for sign in (-1, 1):
            clone = copy.deepcopy(adapter)
            offset = 0
            for p in clone.parameters():
                p.add_(direction[offset:offset+p.numel()].view_as(p), alpha=sign * epsilon)
                offset += p.numel()
            values.append(terms(clone, sampled, teacher, pos, target)[i].item())
        difference_gradient = (values[1] - values[0]) / (2 * epsilon)
        expected = grad.norm().item() / weight
        assert values[0] < base[i].item() < values[1]
        assert abs(difference_gradient / expected - 1) < 0.025
        results[tag] = dict(raw_minus=values[0], raw_before=base[i].item(), raw_plus=values[1],
                            finite_difference=difference_gradient, autograd=expected)
    return dict(l2_perturbation=epsilon, components=results)


def summary(samples):
    a = np.array(samples)
    return dict(median=float(np.median(a)), q10=float(np.quantile(a, .1)), q90=float(np.quantile(a,.9)),
                min=float(a.min()), max=float(a.max()))


@torch.no_grad()
def holdout_scores(adapter, fast, weighted_hint_grad, lr, feedback, pos):
    # Holding momentum, decay, predictions, labels and batch fixed, removing the
    # auxiliary gradient increases the virtual SGD parameters by lr * g_hint.
    without = {}
    offset = 0
    for key, value in fast.items():
        grad = weighted_hint_grad[offset:offset+value.numel()].view_as(value)
        without[key] = value.detach() + lr * grad
        offset += value.numel()
    def probabilities(parameters):
        delta = functional_call(adapter,parameters,(feedback["h"],feedback["visual"],pos))
        scores = feedback["logits"].float() + F.pad(delta[...,3:],(0,3))
        scores[:,:,:2] = -torch.inf
        scores[:,pos%10!=1,2] = -torch.inf
        filtered = scores.masked_fill(scores < scores.topk(10,-1).values[:,:,-1:], -torch.inf)
        return filtered.softmax(-1)[feedback["mask"]]
    a = probabilities(fast)
    b = probabilities(without)
    return ((a-b).abs().sum(1)/2).cpu().numpy(), int((a.argmax(1)!=b.argmax(1)).sum())


def main():
    r = 2
    torch.manual_seed(c.SEED + r)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    groups = c.get_groups()
    refs = c.reference_ids(groups["A"])
    start = c.ROOT / "round1/models"
    digest = c.file_hash(start/"meta.pt")
    bank = c.Bank(groups["A"], c.ALIGNED/"features")
    sampled_a, sampled_b = (c.SampledBank(groups[s], r, s, digest) for s in ("A", "B"))
    theta = c.load_adapter(start/"meta.pt").train().cuda()
    phi = c.Selector().train().cuda()
    selector_state = torch.load(start/"selector_training_only.pt", map_location="cpu", weights_only=True)
    phi.load_state_dict(selector_state["state_dict"])
    opt = torch.optim.SGD(theta.parameters(), lr=c.LR, momentum=.9, weight_decay=.0001, foreach=False)
    opt_phi = torch.optim.AdamW(phi.parameters(), lr=c.SELECTOR_LR)
    optimizer_states = torch.load(start/"optimizers.pt", map_location="cpu", weights_only=True)
    opt.load_state_dict(optimizer_states["adapter"])
    opt_phi.load_state_dict(optimizer_states["selector"])
    txt, img = (bank.data[k].cuda() for k in ("text", "visual"))
    mot = ((bank.data["motion"]-selector_state["mean"])/selector_state["std"]).cuda()
    pos = torch.arange(300, device="cuda")
    params = tuple(theta.parameters())
    order = [torch.randperm(len(groups[s]),generator=torch.Generator().manual_seed(c.SEED+100*r+i)).split(c.ROUND_BATCH)
             for i,s in enumerate(("A","B"))]
    outer = iter(order[1])
    truth = json.loads((c.ROOT / "round2/training.json").read_text())["updates"]
    discrepancies = []
    norms, cosines, ratios = [], [], []
    probability_changes, top1_changes = [], 0
    w = (c.ACTOR_WEIGHT,c.TEACHER_WEIGHT,c.HINT_WEIGHT)
    for step, ids in enumerate(order[0],1):
        sampled = sampled_a.batch(ids)
        teacher = bank.learner_batch(ids, "cuda")
        neighbors = refs[ids.cuda()]
        meta = step % 4 == 0
        with torch.set_grad_enabled(meta):
            weights = phi(txt[ids], img[ids], txt[neighbors], img[neighbors], mot[neighbors])
        target = (weights[...,None,None] * mot[neighbors]).sum(1)[:,pos//100,:]
        losses = terms(theta, sampled, teacher, pos, target)
        expected = truth[step-1]
        discrepancies.extend(abs(loss.item()-expected[k]) for loss,k in zip(losses, ("actor","anchor_ce","auxiliary")))
        weighted = [weight * loss for weight,loss in zip(w,losses)]
        gradients = [flat_grad(chunk, params) for chunk in weighted]
        norms.append([x.norm().item() for x in gradients])
        hint_sum_ratio = gradients[-1].norm() / (gradients[0]+gradients[1]).norm()
        ratios.append(float(hint_sum_ratio))
        cosines.append([F.cosine_similarity(gradients[i], gradients[j],dim=0).item()
                        for i,j in ((0,1),(0,2),(1,2))])
        if step == 1:
            finite = check_perturbation(theta, sampled, teacher, pos, target.detach(), gradients, w)
            print(json.dumps(finite), flush=True)
        loss = weighted[0]+weighted[1]+weighted[2]
        opt.zero_grad(set_to_none=True)
        if meta:
            grads = torch.autograd.grad(loss,params,create_graph=True)
            fast = c.virtual_sgd(theta, grads, opt)
            b = sampled_b.batch(next(outer))
            changes, top1 = holdout_scores(theta, fast, gradients[2], opt.param_groups[0]["lr"], b, pos)
            probability_changes.append(changes)
            top1_changes += top1
            feedback = c.actor(b, functional_call(theta,fast,(b["h"],b["visual"],pos)))
            gphi = torch.autograd.grad(feedback,tuple(phi.parameters()))
            opt_phi.zero_grad(set_to_none=True)
            for p,g in zip(phi.parameters(),gphi):
                p.grad = g.detach()
            opt_phi.step()
            for p,g in zip(params,grads):
                p.grad = g.detach()
        else:
            loss.backward()
        opt.step()
    final = c.load_adapter(c.ROOT/"round2/models/meta.pt")
    maxdiff = max((p.cpu()-q).abs().max().item() for p,q in zip(theta.parameters(),final.parameters()))
    max_loss_diff = max(discrepancies)
    assert maxdiff < 1e-5 and max_loss_diff < 1e-5
    result = dict(round=r,batches=len(norms), batch_size=4, weights=w,
                  audited="exact in-memory replay of second selector training round, fixed original A+B rollouts",
                  max_checkpoint_element_difference=maxdiff, max_logged_raw_loss_difference=max_loss_diff,
                  component_weighted_l2={k:summary(x) for k,x in zip(("actor","ce","hint"),np.array(norms).T)},
                  gradient_cosine={k:summary(x) for k,x in zip(("actor_ce","actor_hint","ce_hint"),np.array(cosines).T)},
                  hint_norm_over_actor_plus_ce_norm=summary(ratios),
                  virtual_omit_only_demo_feedback_scores={
                      "design":"At 50 outer steps remove only the A hint term from the one-step SGD update. Compare live July top-10 probability distributions on the 4 fixed B sampled prefixes each.",
                      "valid_positions":sum(map(len, probability_changes)), "distinct_B_shots":200,
                      "top1_changes":top1_changes, "positive_TV":int(np.count_nonzero(np.concatenate(probability_changes))),
                      "total_variation":summary(np.concatenate(probability_changes))},
                  numerical_check_first_A_batch=finite)
    (HERE/"inner.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
