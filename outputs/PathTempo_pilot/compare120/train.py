"""Paired 120/30 camera representation pilot. Run with the local GenDoP Python environment."""
import json
import random
import sys
from pathlib import Path

import clip
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from learn_stop import classify
from path_tempo_inputs import CLIP_WEIGHTS, SHOTS, read_manifest

SEEDS = [173, 421, 927]
INTERVALS = 12
FRAMES = 61
EPOCHS = 100
BATCH = 24


def split():
    earlier = json.loads((OUT.parent / "learn_stop_results.json").read_text(encoding="utf-8"))
    table = {r["clip_id"]: r for r in read_manifest()}
    ids = [earlier["train_clip_ids"], [e["clip"] for e in earlier["examples"]]]
    parts = []
    for candidates, limit in zip(ids, [60, 15]):
        candidates = list(candidates)
        random.Random(12030).shuffle(candidates)
        collected = {"start": [], "end": []}
        for key in candidates:
            row = table[key]
            _, phase = classify(row["movement"].lower())
            if len(collected[phase]) < limit:
                collected[phase].append({k:row[k] for k in ["source_id","clip_id","movement","split"]} | {"phase":phase})
        assert all(len(group)==limit for group in collected.values())
        parts.append(collected["start"] + collected["end"])
    assert len({r["source_id"] for part in parts for r in part}) == 150
    return parts


def original(row):
    frames = json.loads((SHOTS/row["clip_id"]/"poses.json").read_bytes())["frames"]
    m = np.array([f["transform_matrix"] for f in frames])
    assert np.isfinite(m).all() and np.allclose(np.linalg.det(m[:, :3,:3]), 1, atol=.002)
    m = np.linalg.solve(m[0], m)
    t = np.linspace(0,1,len(m))
    grid = np.linspace(0,1,FRAMES)
    p = np.stack([np.interp(grid,t,c) for c in m[:,:3,3].T], axis=-1)
    p /= np.linalg.norm(np.diff(p,axis=0),axis=-1).sum()
    q = Slerp(t, Rotation.from_matrix(m[:,:3,:3]))(grid).as_quat()
    return np.column_stack((p,q)).astype("float32")


def arcdist(a,b):
    # Geodesic angle of two xyzw unit quaternions, invariant to quaternion signs.
    minus = torch.linalg.vector_norm(a-b,dim=-1)
    plus = torch.linalg.vector_norm(a+b,dim=-1)
    return 4*torch.atan2(torch.minimum(minus,plus),torch.maximum(minus,plus).clamp_min(1e-8))


def components(a,b):
    return torch.linalg.vector_norm(a[...,:3]-b[...,:3],dim=-1), arcdist(a[...,3:],b[...,3:])


def arc(pose):
    ds, da = components(pose[:,1:],pose[:,:-1])
    u = F.pad((ds+da).cumsum(1),(1,0))
    grid = torch.linspace(0,1,u.size(1),device=u.device).expand_as(u)
    return torch.where(u[:,-1:]>1e-8, u/u[:,-1:].clamp_min(1e-8),grid)


def interpolate(values, knots, u):
    right = torch.searchsorted(knots.contiguous(),u.contiguous(),right=True).clamp(1,knots.size(1)-1)
    left = right-1
    batch = torch.arange(len(knots),device=knots.device)[:,None]
    lo, hi = knots[batch,left],knots[batch,right]
    w = ((u-lo)/(hi-lo).clamp_min(1e-8)).clamp(0,1)[...,None]
    a,b = values[batch,left],values[batch,right]
    if values.size(-1)==1:
        return torch.lerp(a,b,w)
    qa,qb=a[...,3:],b[...,3:]
    qb=torch.where((qa*qb).sum(-1,keepdim=True)<0,-qb,qb)
    return torch.cat((torch.lerp(a[...,:3],b[...,:3],w),F.normalize(torch.lerp(qa,qb,w),dim=-1)),dim=-1)


def grid_like(x,n):
    return torch.linspace(0,1,n,device=x.device).expand(len(x),-1)


def canonical_path(x,n=FRAMES):
    return interpolate(x,arc(x),grid_like(x,n))


def build_poses(delta):
    # Increments in the first-camera coordinate chart. Unit quaternions for interpolation and scoring.
    state=F.pad(delta.cumsum(1),(0,0,1,0))
    pos,rv=state.split(3,-1)
    theta=torch.linalg.vector_norm(rv,dim=-1,keepdim=True)
    quat=torch.cat((0.5*torch.sinc(theta/(2*torch.pi))*rv,torch.cos(theta/2)),dim=-1)
    return torch.cat((pos,quat),dim=-1)


class Predictor(nn.Module):
    def __init__(self,factor):
        super().__init__()
        width=64 if factor else 65
        self.trunk=nn.Sequential(nn.Linear(512,width),nn.GELU())
        self.pose=nn.Linear(width,INTERVALS*6)
        self.clock=nn.Linear(width,INTERVALS) if factor else None

    def forward(self,x):
        h=self.trunk(x)
        raw=build_poses(self.pose(h).reshape(-1,INTERVALS,6)/INTERVALS)
        t=grid_like(raw,FRAMES)
        knots=grid_like(raw,INTERVALS+1)
        if self.clock is None:
            output=interpolate(raw,knots,t)
            return output,canonical_path(output),arc(output),raw
        step=F.softplus(self.clock(h))
        uk=F.pad(step.cumsum(1)/step.sum(1,keepdim=True),(1,0))
        u=interpolate(uk[...,None],knots,t)[...,0]
        s=arc(raw)
        return interpolate(raw,s,u),interpolate(raw,s,t),u,raw


def metric(a,b):
    distance,angle=components(a,b)
    return (distance+angle).mean(1)


def score(pred,ref):
    path=metric(canonical_path(pred),canonical_path(ref))
    tempo=(arc(pred)-arc(ref)).abs().mean(1)
    traj=metric(pred,ref)
    return torch.stack((path,tempo,traj),dim=-1)


def encode(rows):
    device="cuda" if torch.cuda.is_available() else "cpu"
    model,_=clip.load(str(CLIP_WEIGHTS),device=device,jit=False)
    chunks=[]
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            tokens=clip.tokenize([r["movement"] for r in rows[start:start+32]],truncate=True).to(device)
            chunks.append(F.normalize(model.encode_text(tokens).float(),dim=-1).cpu())
    return torch.cat(chunks).clone()


def fit(seed,factor,x,ref):
    torch.manual_seed(seed)
    order=torch.Generator().manual_seed(seed+1000)
    model=Predictor(factor)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    shape=canonical_path(ref)
    prog=arc(ref)
    model.train()
    for _ in range(EPOCHS):
        for ix in torch.randperm(len(x),generator=order).split(BATCH):
            pred,path,u,_=model(x[ix])
            loss=metric(pred,ref[ix]).mean()+.5*metric(path,shape[ix]).mean()+.5*(u-prog[ix]).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
    return model.eval()


def summary(arr):
    # Pair by source/shot. Seeds repeat training on the same split.
    shot=arr.mean(axis=0)
    return {"mean":shot.mean(axis=0).tolist(),"per_seed":arr.mean(axis=1).tolist(),"by_shot":shot.tolist()}


def main():
    torch.set_num_threads(2)
    train,test=split()
    rows=train+test
    (OUT/"split.json").write_text(json.dumps({"train":train,"test":test},indent=2),encoding="utf-8")
    x=encode(rows)
    n=len(train)
    mu=x[:n].mean(0)
    sd=x[:n].std(0).clamp_min(.004)
    x=(x-mu)/sd
    ref=torch.from_numpy(np.stack([original(row) for row in rows]))
    assert torch.isfinite(x).all() and torch.isfinite(ref).all()
    A=next(i for i,r in enumerate(test) if r["phase"]=="end")
    B=next(i for i,r in enumerate(test) if r["phase"]=="start")
    all_scores={}
    saved={}
    counts={}
    for name,factor in [("direct",False),("path_tempo",True)]:
        scores=[]
        for seed in SEEDS:
            model=fit(seed,factor,x[:n],ref[:n])
            with torch.no_grad():
                pred,path,u,raw=model(x[n:])
                m=score(pred,ref[n:])
                assert torch.isfinite(m).all()
                scores.append(m.numpy())
                saved[f"{name}_{seed}"]=pred.numpy()
                counts[name]=sum(p.numel() for p in model.parameters())
                if seed==SEEDS[0]:
                    torch.save({"state":model.state_dict(),"feature_mean":mu,"feature_sd":sd,
                                "model":name,"seed":seed},OUT/f"{name}.pt")
                    if factor:
                        cross=interpolate(raw[A:A+1],arc(raw[A:A+1]),u[B:B+1])
                        saved.update(cross=cross[0].numpy(),u_A=u[A].numpy(),u_B=u[B].numpy(),
                                     branch_path_A=path[A].numpy(),branch_path_B=path[B].numpy())
            print(name,seed,m.mean(0).tolist(),flush=True)
        all_scores[name]=np.stack(scores)
    saved["reference"]=ref[n:].numpy()
    np.savez_compressed(OUT/"predictions.npz",**saved)
    delta=(all_scores["path_tempo"]-all_scores["direct"]).mean(axis=0)
    rng=np.random.default_rng(12030)
    ci=np.quantile(delta[rng.integers(0,len(test),(5000,len(test)))].mean(1),[.025,.975],axis=0)
    def desc(t):
        pos,q=t[:,:3],t[:,3:]
        mats=np.broadcast_to(np.eye(4),(len(t),4,4)).copy()
        mats[:,:3,:3]=Rotation.from_quat(q).as_matrix()
        mats[:,:3,3]=pos
        return mats.round(8).tolist()
    demo={"seed":SEEDS[0],"A":test[A],"B":test[B],"fps_for_preview":15,
          "timeline":"61 equally spaced samples of normalized shot time, first camera frame, normalized length",
          "A_predicted":desc(saved["path_tempo_173"][A]),"B_predicted":desc(saved["path_tempo_173"][B]),
          "A_path_B_tempo":desc(saved["cross"]), "A_predicted_progress":saved["u_A"].tolist(),
          "B_predicted_progress":saved["u_B"].tolist(),"A_real":desc(saved["reference"][A]),"B_real":desc(saved["reference"][B])}
    (OUT/"cross_example.json").write_text(json.dumps(demo,ensure_ascii=False),encoding="utf-8")
    report={"training_shots":n,"test_shots":len(test),"parameters":counts,"seeds":SEEDS,
            "epochs":EPOCHS,"batch_size":BATCH,"frames":FRAMES,"control_intervals":INTERVALS,
            "metric_order":["path","tempo","trajectory"],"metric":"Path: discrepancy at equal progress, trajectory: discrepancy at equal time. Both average xyz Euclidean error plus SO(3) angle in radians; translation normalized by the reference clip travel before training, never renormalize prediction to its reference. Tempo: mean absolute difference of normalized motion progress recovered from final poses. Progress uses sum of Euclidean translation and angular distance in radians.",
            "direct":summary(all_scores["direct"]),"path_tempo":summary(all_scores["path_tempo"]),
            "paired_delta_mean":delta.mean(0).tolist(),"paired_ci95":ci.tolist(),"wins":(delta<0).sum(0).tolist(),
            "demo_indices":[A,B],"demo_selection":"First end-rest shot and first start-rest shot in fixed test order; first training seed.",
            "train_objective":"mean time-pose loss + 0.5*equal-progress pose loss + 0.5*clock L1, recalculate path and progress for the direct head; factorized model has explicit branch supervision"}
    (OUT/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("paired deltas (factor minus direct)",report["paired_delta_mean"],"CI",ci.tolist(),flush=True)


if __name__=="__main__":
    main()
