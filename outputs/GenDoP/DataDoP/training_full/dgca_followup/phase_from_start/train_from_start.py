"""Controlled from-initialization comparison of fixed and predicted stage routing."""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import calibrate_strengths as cal
from train_variant import DemonstrationTargets, warmup
from phase_adapter import PhaseAdapter, Selector, phase_loss, save_phase_adapter, load_phase_adapter

cl, pilot, dgca = cal.cl, cal.cl.pilot, warmup.dgca
PHASE_WEIGHT = .15
COHORT = OUT.parent / "paired3_pilot/cohort.json"


def weight_digest(module):
    result = hashlib.sha256()
    for name, value in module.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


class TrainingData:
    def __init__(self):
        manifest = warmup.csv_rows(warmup.SPLIT/"manifest.csv")
        cohort = cal.read(COHORT)
        a, meta, held = cal.partition()
        self.rows = {}
        self.prefix = {}
        for split, subset, keys in (("A", a, cohort["A"]), ("B", meta, cohort["B_meta"])):
            rows = [r for r in manifest if r["split"] == split]
            local = {r["clip_id"]:i for i,r in enumerate(rows)}
            index = np.asarray([local[k] for k in keys])
            assert set(keys) <= {r["clip_id"] for r in subset}
            self.rows[split] = [rows[i] for i in index]
            storage = warmup.PrefixCache(split, warmup.split_ids(manifest, split))
            h, base, label, visual = storage.batch(torch.from_numpy(index))
            self.prefix[split] = (h, base, label, visual)
            if split == "A":
                self.a_map = torch.as_tensor(index, device="cuda")
        assert not {r["source_id"] for r in self.rows["A"]} & {r["source_id"] for r in self.rows["B"]}
        assert not {r["source_id"] for r in held} & {r["source_id"] for r in self.rows["B"]}
        ai = warmup.split_ids(manifest, "A")
        def rank(key):
            return torch.from_numpy(np.load(warmup.RANK/(key+".npy"),mmap_mode="r")[ai]).cuda()
        self.text, self.image = rank("text_unit"), rank("image_unit")
        raw = rank("motion_phase")
        mean,std = raw.mean(0,keepdim=True),raw.std(0,unbiased=False,keepdim=True).clamp_min(1e-6)
        self.motion = (raw-mean)/std
        self.refs = torch.from_numpy(np.load(warmup.SPLIT/"train_references.npy").astype(np.int64)).cuda()
        demo = DemonstrationTargets("event")
        self.target = demo.bind(mean,std,"cuda")
        self.signature = demo.signature
        self.phase = torch.from_numpy(np.load(demo.cache/"phases.npy")).cuda().long()
        self.pos = torch.arange(300,device="cuda")

    def batch(self, split, ids):
        return tuple(field[ids] for field in self.prefix[split])

    def target_for(self, selector, ids, outer):
        ix = self.a_map[ids]
        near = self.refs[ix]
        with torch.set_grad_enabled(outer):
            w = selector(self.text[ix],self.image[ix],self.text[near],self.image[near],self.motion[near])
            target = self.target(ix, near, w, self.motion, self.pos//100)
        return target,self.phase[ix]


def update(adapter, selector, opt, meta_opt, loss, feedback=None):
    opt.zero_grad(set_to_none=True)
    if feedback is None:
        loss.backward()
        norm = None
    else:
        params = tuple(adapter.parameters())
        grads = torch.autograd.grad(loss,params,create_graph=True)
        fast = dgca.virtual_sgd(adapter,grads,opt)
        outer_loss = feedback(fast)
        phi = tuple(selector.parameters())
        meta = torch.autograd.grad(outer_loss,phi)
        norm = torch.stack([v.detach().square().sum() for v in meta]).sum().sqrt().item()
        assert np.isfinite(norm)
        meta_opt.zero_grad(set_to_none=True)
        for param, grad in zip(phi,meta,strict=True):
            param.grad = grad.detach()
        meta_opt.step()
        for param, grad in zip(params,grads,strict=True):
            param.grad = grad.detach()
    opt.step()
    return norm


def initial(learned):
    torch.manual_seed(warmup.SEED)
    adapter = PhaseAdapter(learned_phase=learned).cuda()
    selector = Selector().cuda()
    opt = torch.optim.SGD(adapter.parameters(),lr=dgca.ADAPTER_LR,momentum=dgca.MOMENTUM,
                          weight_decay=dgca.WEIGHT_DECAY,foreach=False)
    meta = torch.optim.AdamW(selector.parameters(),lr=dgca.SELECTOR_LR)
    return adapter,selector,opt,meta


def train(data, arm, spec):
    dest = OUT/arm
    dest.mkdir(exist_ok=True)
    check = dest/"warmup.json"
    if check.is_file():
        saved = cal.read(check)
        assert saved["protocol"] == spec and saved["adapter_sha256"] == warmup.sha(dest/"adapter.pt")
        return
    started = time.perf_counter()
    adapter,selector,opt,mopt = initial(arm=="learned")
    initial_weights = weight_digest(adapter)
    initial_selector = weight_digest(selector)
    h,_,_,v = data.batch("A",slice(0,4))
    with torch.no_grad():
        assert torch.count_nonzero(adapter(h,v,data.pos)) == 0
    epochs = []
    step = 0
    for epoch in range(dgca.EPOCHS):
        order = torch.randperm(len(data.rows["A"]),generator=torch.Generator().manual_seed(warmup.SEED+1+epoch))
        records = []
        for ids in order.split(dgca.BATCH):
            step += 1
            outer = step%dgca.META_EVERY == 0
            h,base,label,v = data.batch("A",ids)
            delta,hint,logits = adapter.predict_with_phase(h,v,data.pos)
            target,phase = data.target_for(selector,ids,outer)
            ce = dgca.ce(base,delta,label)
            aux = F.smooth_l1_loss(hint,target)
            stage_ce = phase_loss(logits,phase)
            loss = ce+dgca.AUX_WEIGHT*aux+PHASE_WEIGHT*stage_ce
            feedback = None
            if outer:
                draw = step//dgca.META_EVERY-1
                cycle,within = divmod(draw,len(data.rows["B"])//dgca.BATCH)
                bo = torch.randperm(len(data.rows["B"]),generator=torch.Generator().manual_seed(warmup.SEED+10000+cycle))
                bh,bb,bl,bv = data.batch("B",bo[within*dgca.BATCH:(within+1)*dgca.BATCH])
                def feedback(fast):
                    return dgca.ce(bb,functional_call(adapter,fast,(bh,bv,data.pos)),bl)
            hyper = update(adapter,selector,opt,mopt,loss,feedback)
            records.append((ce.item(),aux.item(),stage_ce.item(),hyper if hyper is not None else 0))
        arr = np.asarray(records)
        assert np.isfinite(arr).all() and arr[:,3].max() > 0
        epochs.append(dict(epoch=epoch+1, ce=arr[:,0].mean(),aux=arr[:,1].mean(),phase_ce=arr[:,2].mean(),
                           nonzero_hypergradients=int((arr[:,3]>0).sum())))
        print(arm,epochs[-1],flush=True)
    save_phase_adapter(dest/"adapter.pt",adapter)
    dgca.atomic_checkpoint(dict(state_dict=selector.cpu().state_dict()),dest/"selector.pt")
    dgca.atomic_checkpoint(dict(adapter=opt.state_dict(),selector=mopt.state_dict()),dest/"optimizers.pt")
    cal.ev.save(check,dict(protocol=spec,initial_weights=initial_weights,initial_selector=initial_selector,
        initial_residual_exact_zero=True, updates=step, outer_updates=step//dgca.META_EVERY,
        history=epochs, elapsed_seconds=time.perf_counter()-started, adapter_sha256=warmup.sha(dest/"adapter.pt")))


def collect_group(backbone, adapter, data, split, size=4):
    rows=data.rows[split][:size]
    requests,truth=[],[]
    for r in rows:
        with np.load(cl.DATA/"features"/(r["clip_id"]+".npz")) as f:
            requests.append((r["movement"], f["visual"].astype(np.float32)))
            truth.append(f["c2w"])
    by_draw, costs, base_cost, lengths=[],[],[],[]
    for j in range(3):
        seeds=[cal.refs.reference_seed(r["clip_id"],j) for r in rows]
        base=cal.ev.july.rollout(backbone,[r["movement"] for r in rows],seeds,"july")
        batch=cl.sampling.collect(backbone,adapter,requests,seeds)
        ids=batch["native_ids"]
        length=np.array([int(e[0]+1) if len(e:=np.flatnonzero(s==backbone.opt.eos_token_id)) else len(s) for s in ids])
        costs.append([pilot.trajectory_cost(s[:n],t)[0] for s,n,t in zip(ids,length,truth,strict=True)])
        base_cost.append([pilot.trajectory_cost(s,t)[0] for s,t in zip(base,truth,strict=True)])
        by_draw.append(batch)
        lengths.append(length)
    fields = {k:torch.from_numpy(np.stack([r[k] for r in by_draw],axis=1).reshape(-1,*by_draw[0][k].shape[1:])).cuda()
              for k in by_draw[0]}
    gaps = (np.asarray(costs)-np.asarray(base_cost)).mean(0)
    signal = gaps+.1*np.tanh(gaps/.1)
    fields["mask"] = data.pos[None] < torch.as_tensor(np.array(lengths).T.reshape(-1),device="cuda")[:,None]
    fields["adv"] = torch.as_tensor(signal,dtype=torch.float32,device="cuda").repeat_interleave(3)
    fields["adv"] = fields["adv"] * (300/fields["mask"].sum(1))
    return fields


def closed_smoke(data):
    backbone = cal.ev.july.old.build_model(geometry_token_offset=0)
    rows=data.rows["A"][:2]
    prompts=[r["movement"] for r in rows]
    seeds=[cal.refs.reference_seed(r["clip_id"],0) for r in rows]
    vis=torch.from_numpy(np.stack([np.load(cl.DATA/"features"/(r["clip_id"]+".npz"))["visual"] for r in rows])).cuda()
    baseline=cal.ev.july.rollout(backbone,prompts,seeds,"july")
    report={}
    for arm in ("fixed","learned"):
        adapter,selector,opt,mopt=initial(arm=="learned")
        init_seq=cal.ev.july.rollout(backbone,prompts,seeds,"july",adapter.eval(),vis)
        assert all(np.array_equal(x,y) for x,y in zip(baseline,init_seq,strict=True))
        adapter.load_state_dict(load_phase_adapter(OUT/arm/"adapter.pt").state_dict())
        selector.load_state_dict(torch.load(OUT/arm/"selector.pt",map_location="cpu",weights_only=True)["state_dict"])
        opts=torch.load(OUT/arm/"optimizers.pt",map_location="cpu",weights_only=True)
        opt.load_state_dict(opts["adapter"])
        mopt.load_state_dict(opts["selector"])
        opt.param_groups[0]["lr"]=pilot.LR
        mopt.param_groups[0]["lr"]=pilot.SELECTOR_LR
        before=weight_digest(adapter)
        before_selector=weight_digest(selector)
        a,b=(collect_group(backbone,adapter.eval(),data,split) for split in ("A","B"))
        assert a["adv"].abs().sum() > 0 and b["adv"].abs().sum() > 0
        adapter.train()
        ids=torch.arange(4)
        h,bb,ll,vis4=data.batch("A",ids)
        main_ce=dgca.ce(bb,adapter(h,vis4,data.pos),ll)
        d,hint,logits=adapter.predict_with_phase(a["h"],a["visual"],data.pos)
        target,phase=data.target_for(selector,ids,True)
        mask=a["mask"]
        auxiliary=F.smooth_l1_loss(hint,target.repeat_interleave(3,0),reduction="none").mean(-1)
        cost=pilot.actor(a,d)*pilot.ACTOR_WEIGHT + pilot.TEACHER_WEIGHT*main_ce
        cost+=pilot.HINT_WEIGHT*((auxiliary*mask).sum(-1)/mask.sum(-1)).mean()
        cost+=PHASE_WEIGHT*phase_loss(logits,phase.repeat_interleave(3,0),mask)
        def feedback(fast):
            return pilot.actor(b,functional_call(adapter,fast,(b["h"],b["visual"],data.pos)))
        norm=update(adapter,selector,opt,mopt,cost,feedback)
        assert norm > 0 and np.isfinite(cost.item())
        assert before != weight_digest(adapter) and before_selector != weight_digest(selector)
        report[arm]=dict(initial_raw_tokens_exact_vs_frozen=True,action_samples_A=12,action_samples_B_meta=12,
                         shared_candidate_baseline_seeds=True, loss=cost.item(), selector_hypergradient=norm,
                         updated_both=True, saved_warmup_unmodified=True)
        print("closed loop smoke",arm,report[arm],flush=True)
    cal.ev.save(OUT/"generated_prefix_smoke.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["warmup","closed-smoke"])
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    data=TrainingData()
    if args.mode=="warmup":
        spec=dict(A=1024,B_meta=256,B_select=256,epochs=dgca.EPOCHS,batch=dgca.BATCH,alpha=.5,
                  event_candidates=32,phase_weight=PHASE_WEIGHT,seed=warmup.SEED,
                  cohort_sha256=warmup.sha(COHORT),architecture_sha256=warmup.sha(OUT/"phase_adapter.py"),
                  trainer_sha256=warmup.sha(Path(__file__)),demo=data.signature,
                  contrast="Both heads get the same planned-phase CE; fixed or predicted features routed to correction.")
        for arm in ("fixed","learned"):
            train(data,arm,spec)
        runs=[cal.read(OUT/a/"warmup.json") for a in ("fixed","learned")]
        assert runs[0]["initial_selector"]==runs[1]["initial_selector"] and runs[0]["initial_weights"]==runs[1]["initial_weights"]
    else:
        closed_smoke(data)
