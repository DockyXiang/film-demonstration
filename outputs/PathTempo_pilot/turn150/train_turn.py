"""Four equally budgeted text-to-trajectory decoders on unseen bend/timing combinations."""
import json
import sys
from pathlib import Path

import clip
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.transform import Rotation

from turn_data import ROOT,TIME,TARGET,WORDS,pose_at,corner,reference
from path_tempo_inputs import CLIP_WEIGHTS
sys.path.insert(0,str(ROOT.parent/"compare120"))
from train import interpolate,grid_like,metric,arcdist

METHODS=["ds","ds_retime","arc_rule","joint"]
SEEDS=[173,421,927]
N=16
EPOCHS=70
BATCH=30


def text_vectors(texts,encoder,dev):
    with torch.no_grad():
        tokens=clip.tokenize(texts,truncate=True).to(dev)
        return F.normalize(torch.cat([encoder.encode_text(chunk).float() for chunk in tokens.split(32)]),dim=-1).cpu().numpy()


def text_table(train,texts,encoder,dev,ncomp):
    vocab=sorted(set(texts));vec=text_vectors(vocab,encoder,dev)
    table=dict(zip(vocab,vec))
    tr=np.stack([table[c] for c in train]);mean=tr.mean(0)
    _,s,v=np.linalg.svd(tr-mean,full_matrices=False)
    k=min(ncomp,int((s>s[0]*1e-4).sum()))
    transformed=(vec-mean)@v[:k].T/np.maximum(s[:k]/np.sqrt(len(tr)),.012)
    return dict(zip(vocab,transformed.astype("float32")))


def ds_values(m):
    p=m[:,:3];r=Rotation.from_quat(m[:,3:])
    dp=np.diff(p,axis=0); dr=(r[:-1].inv()*r[1:]).as_rotvec()
    a=np.linalg.norm(dp,axis=1,keepdims=True);b=np.linalg.norm(dr,axis=1,keepdims=True)
    return np.concatenate((dp/np.maximum(a,1e-8),dr/np.maximum(b,1e-8),
                           np.log(a+1e-6),np.log(b+1e-6)),axis=-1)


def inputs():
    meta=json.loads((ROOT/"split.json").read_text())
    data=np.load(ROOT/"routes.npz")
    dev="cuda" if torch.cuda.is_available() else "cpu"
    enc,_=clip.load(str(CLIP_WEIGHTS),device=dev,jit=False)
    routes=[r["route"] for r in meta]
    route_vec=text_table(routes[:120],routes,enc,dev,32)
    tempo_vec=text_table(list(WORDS.values()),list(WORDS.values()),enc,dev,3)
    out={k:[] for k in ["route","tempo","ref","u","geometry","native","ds_ref","ds_geom","ds_native"]}
    items=[]
    for i,(r,g,nat) in enumerate(zip(meta,data["geometry"],data["native_progress"])):
        native=pose_at(g,nat)
        for t in r["tempos"]:
            ref,u=reference(g,nat,r["corner_u"],t)
            for k,v in dict(route=route_vec[r["route"]],tempo=tempo_vec[WORDS[t]],ref=ref,u=u,
                            geometry=g,native=native,ds_ref=ds_values(ref[::5]),ds_geom=ds_values(g[::5]),
                            ds_native=ds_values(native[::5])).items():out[k].append(v)
            items.append({"index":i,"clip":r["clip_id"],"label":t,"family":r["family"],"source":r["source_id"]})
    return {k:torch.tensor(np.stack(v),dtype=torch.float32) for k,v in out.items()},items


def trans_arc(m):
    s=F.pad(torch.linalg.vector_norm(m[:,1:,:3]-m[:,:-1,:3],dim=-1).cumsum(1),(1,0))
    return s/s[:,-1:].clamp_min(1e-8)


def compose(a,b):
    v=a[...,:3];w=b[...,:3]
    return torch.cat((a[...,3:]*w+b[...,3:]*v+torch.linalg.cross(v,w),a[...,3:]*b[...,3:]-(v*w).sum(-1,keepdim=True)),dim=-1)


def decode(raw):
    d=F.normalize(raw[...,:3],dim=-1); axis=F.normalize(raw[...,3:6],dim=-1)
    # Fixed offsets are shared initialization biases on physical log step size.
    logs=(raw[...,6:]+raw.new_tensor([-np.log(N),-4.8])).clamp(-14,1.2)
    mag=logs.exp()
    p=F.pad((mag[...,:1]*d).cumsum(1),(0,0,1,0))
    half=.5*mag[...,1:]
    q=torch.cat((axis*torch.sin(half),torch.cos(half)),dim=-1)
    stride=1
    while stride<N:
        q=torch.cat((q[:,:stride],compose(q[:,:-stride],q[:,stride:])),dim=1)
        stride*=2
    one=torch.zeros_like(q[:,:1]);one[...,3]=1
    m=torch.cat((p,torch.cat((one,F.normalize(q,dim=-1)),dim=1)),dim=-1)
    return m,torch.cat((d,axis,logs),dim=-1)


def step_loss(pred,target):
    # Near-zero steps have little informative direction.
    mag=target[...,6:].exp()
    tr=((1-(pred[...,:3]*target[...,:3]).sum(-1))*mag[...,0]*N).mean()
    rot=((1-(pred[...,3:6]*target[...,3:6]).sum(-1))*mag[...,1]*N).mean()
    sizes=F.smooth_l1_loss(pred[...,6:],target[...,6:])
    return tr+.4*rot+.25*sizes


def clock(curve_logits):
    inc=F.softplus(curve_logits)+1e-6
    u=F.pad(inc.cumsum(1)/inc.sum(1,keepdim=True),(1,0))
    return interpolate(u[...,None],grid_like(u,N+1),grid_like(u,len(TIME)))[...,0]


class Model(nn.Module):
    def __init__(self,name,nroute,ntempo):
        super().__init__()
        self.name=name
        has_clock=name in ("ds_retime","joint")
        total_in=nroute+ntempo
        if has_clock:
            self.timing=nn.Sequential(nn.Linear(total_in,32),nn.GELU(),nn.Linear(32,N))
        nclock=sum(p.numel() for p in self.parameters())
        dim=total_in if name=="ds" else nroute
        h=round((30000-nclock-N*8)/(dim+1+N*8))
        self.spatial=nn.Sequential(nn.Linear(dim,h),nn.GELU(),nn.Linear(h,N*8))

    def forward(self,r,t):
        both=torch.cat((r,t),dim=-1)
        shape,ds=decode(self.spatial(both if self.name=="ds" else r).reshape(-1,N,8))
        u=clock(self.timing(both)) if hasattr(self,"timing") else None
        return shape,ds,u


def train_one(name,seed,data):
    torch.manual_seed(seed)
    net=Model(name,data["route"].size(1),data["tempo"].size(1))
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    order=torch.Generator().manual_seed(seed+17)
    n=240
    for _ in range(EPOCHS):
        for ix in torch.randperm(n,generator=order).split(BATCH):
            shape,ds,u=net(data["route"][ix],data["tempo"][ix])
            t=grid_like(shape,len(TIME));uniform=grid_like(shape,N+1)
            seq=interpolate(shape,uniform,t)
            s=trans_arc(shape)
            geometry=interpolate(shape,s,t)
            key={"ds":"ref","ds_retime":"native","arc_rule":"geom","joint":"geom"}[name]
            target=data["geometry" if key=="geom" else key][ix]
            loss=step_loss(ds,data["ds_"+key][ix])+.8*metric(seq,target).mean()+.55*metric(geometry,data["geometry"][ix]).mean()
            if u is not None:
                loss=loss+1.4*(u-data["u"][ix]).abs().mean()
            if name=="joint":
                pred=interpolate(shape,s,u)
                loss=loss+.8*metric(pred,data["ref"][ix]).mean()
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3)
            opt.step()
    return net.eval()


def rule_curve(shape,ids,mean_time):
    curves=[]
    for m,row in zip(shape.detach().numpy(),ids):
        u=corner(m[:,:3])["u"]
        curves.append(np.interp(TIME,[0,mean_time[row["label"]],1],[0,u,1]))
    return torch.tensor(np.array(curves),dtype=shape.dtype)


def main():
    torch.set_num_threads(2)
    data,items=inputs()
    assert len(items)==300 and all(r["index"]<120 for r in items[:240])
    means={label:float(np.mean([corner(x[:,:3])["time"] for x,it in zip(data["ref"][:240].numpy(),items[:240])
                                if it["label"]==label])) for label in TARGET}
    save={"ref":data["ref"][240:].numpy()};counts={};ix=slice(240,None)
    # Save the fitted text features for the controlled vocabulary with the first-seed models.
    np.savez_compressed(ROOT/"text_features.npz",route=data["route"].numpy(),tempo=data["tempo"].numpy())
    checkpoints={}
    for seed in SEEDS:
        for name in METHODS:
            net=train_one(name,seed,data)
            with torch.no_grad():
                shape,_,u=net(data["route"][ix],data["tempo"][ix])
                if name=="ds":
                    pred=interpolate(shape,grid_like(shape,N+1),grid_like(shape,len(TIME)))
                else:
                    if name=="arc_rule":u=rule_curve(shape,items[240:],means)
                    pred=interpolate(shape,trans_arc(shape),u)
                assert torch.isfinite(pred).all()
                save[f"{name}_{seed}"]=pred.numpy()
                counts[name]=sum(p.numel() for p in net.parameters())
                if seed==SEEDS[0]:
                    checkpoints[name]=net.state_dict()
                print(name,seed,counts[name],flush=True)
    np.savez_compressed(ROOT/"predictions.npz",**save)
    torch.save(dict(seed=SEEDS[0],states=checkpoints),ROOT/"first_seed_models.pt")
    (ROOT/"protocol.json").write_text(json.dumps(dict(seeds=SEEDS,epochs=EPOCHS,batch=BATCH,
          updates=EPOCHS*240//BATCH,parameters=counts,rule_times=means,items=items,
          example="First held-out source, first training seed; display both requested timings.",
          scoring="Same detector on all outputs. Correct sign and relaxed bend criteria required. Failed turn gets one unit of duration and one of reference path length. Joint success: both requested timings within 0.10 shot duration and both corner positions within 0.15 reference travel."),indent=2),encoding="utf-8")


if __name__=="__main__":main()
