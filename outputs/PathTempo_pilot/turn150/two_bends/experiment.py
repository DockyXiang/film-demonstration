"""Frozen one-bend generators on a real two-bend route; time one event with the original rule."""
import json
import random
import sys
from pathlib import Path

import clip
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation,Slerp

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from turn_data import ROOT,WORDS,TIME,Q,progress,interp,pose_at,word,corner
from path_tempo_inputs import CLIP_WEIGHTS, SHOTS, read_manifest
from train_turn import METHODS,Model,text_vectors,interpolate,grid_like,trans_arc,rule_curve

TARGETS=[.2,.8]
S=np.linspace(0,1,61)
I,J=np.triu_indices(len(S),1)
K=np.arange(len(S),dtype=float)
VALID_PAIRS=[(i,j) for i in range(9,44) for j in range(i+10,52)]
FST,SND=np.array(VALID_PAIRS).T


def analyse(xyz,strict=False):
    """Select up to two supported bends by piecewise-linear 3-D fit, without requested times."""
    native,L=progress(xyz)
    if L<1e-4:return []
    p=interp(xyz,native,S)
    y=(p-p[0])/L
    def sums(values):
        pre=np.concatenate((np.zeros_like(values[:1]),np.cumsum(values,axis=0)))
        return pre[J+1]-pre[I]
    n=J-I+1
    v=(y[J]-y[I])/(J-I)[:,None];a=y[I]-I[:,None]*v
    dot=lambda a,b:np.sum(a*b,axis=1)
    loss=sums(dot(y,y))-2*dot(a,sums(y))-2*dot(v,sums(y*K[:,None]))+n*dot(a,a)+2*sums(K)*dot(a,v)+sums(K*K)*dot(v,v)
    cost=np.full((len(S),len(S)),np.inf);cost[I,J]=np.maximum(loss,0)
    single=np.arange(9,52);loss1=cost[0,single]+cost[single,-1]
    best1=int(single[np.argmin(loss1)])
    loss2=cost[0,FST]+cost[FST,SND]+cost[SND,-1]
    best2=[int(z) for z in VALID_PAIRS[int(np.argmin(loss2))]]
    def assess(ks,err):
        idx=[0,*ks,len(p)-1]
        seg=np.diff(p[idx],axis=0);l=np.linalg.norm(seg,axis=1)
        if np.min(l)<1e-6:return None
        if min(l/(L*np.diff(S[idx])))<(.88 if strict else .76):return None
        if min(np.linalg.norm(seg[:,[0,2]],axis=1)/l)<(.64 if strict else .45):return None
        if np.sqrt(err/len(S))>(.035 if strict else .065):return None
        def yaw(d,e):
            return float(np.degrees(np.arctan2(d[0]*e[2]-d[2]*e[0],d[[0,2]]@e[[0,2]])))
        records=[]
        for t,k in enumerate(ks):
            d,e=seg[t:t+2];ang=yaw(d,e)
            loc=yaw(p[k]-p[k-4],p[k+4]-p[k])
            if not ((45 if strict else 32)<=abs(ang)<=(150 if strict else 155)
                    and np.sign(loc)==np.sign(ang) and abs(loc)>=(20 if strict else 14)):return None
            records.append(dict(xyz=p[k].tolist(),u=float(S[k]),time=float(np.interp(S[k],native,np.linspace(0,1,len(native)))),
                                yaw=ang,incoming=(d/l[t]).tolist(),outgoing=(e/l[t+1]).tolist()))
        return records
    # A second knot must improve the best single-bend fit as well as pass both angle tests.
    if min(loss2)<(.55 if strict else .7)*min(loss1):
        bends=assess(best2,min(loss2))
        if bends:return bends
    if min(loss1)<.8*cost[0,-1]:
        bends=assess([best1],min(loss1))
        if bends:return bends
    return []


def aligned_reference(row):
    frames=json.loads((SHOTS/row["clip_id"]/"poses.json").read_bytes())["frames"]
    m=np.array([f["transform_matrix"] for f in frames])
    if len(m)<40 or not np.isfinite(m).all() or not np.allclose(np.linalg.det(m[:,:3,:3]),1,atol=.002):return
    m=np.linalg.solve(m[0],m)
    pos=m[:,:3,3];p=gaussian_filter1d(pos,1.6,axis=0,mode="nearest");p-=p[0].copy()
    s,L=progress(p)
    if L<.002 or progress(pos)[1]>1.32*L:return
    p/=L
    bends=analyse(p,True)
    if len(bends)!=2 or bends[0]["yaw"]*bends[1]["yaw"]>=0:return
    keep=np.r_[True,np.diff(s)>1e-10]
    quat=Slerp(s[keep],Rotation.from_matrix(m[keep,:3,:3]))(np.clip(Q,s[keep][0],s[keep][-1])).as_quat()
    geom=np.column_stack((interp(p,s,Q),quat))
    bends=analyse(geom[:,:3],True)
    if len(bends)!=2 or bends[0]["yaw"]*bends[1]["yaw"]>=0:return
    directions=[word(np.array(bends[0]["incoming"])),word(np.array(bends[0]["outgoing"])),word(np.array(bends[1]["outgoing"]))]
    if directions[0]==directions[1] or directions[1]==directions[2]:return
    t_native=np.interp([b["u"] for b in bends],s,np.linspace(0,1,len(s)))
    reference_time=np.interp(TIME,[0,*TARGETS,1],[0,*t_native,1])
    ref=pose_at(geom,np.interp(reference_time,np.linspace(0,1,len(s)),s))
    checked=analyse(ref[:,:3],True)
    if len(checked)!=2 or any(np.sign(b["yaw"])!=np.sign(g["yaw"]) or abs(b["time"]-target)>.035 for b,g,target in zip(checked,bends,TARGETS)):return
    return geom,ref,bends,directions


def choose(manifest):
    used={r["source_id"] for r in manifest}
    old=json.loads((ROOT.parent/"compare120/split.json").read_text(encoding="utf-8"))
    used.update(r["source_id"] for group in old.values() for r in group)
    used.add(json.loads((ROOT/"new_rule_example/result.json").read_text(encoding="utf-8"))["source"])
    rows=read_manifest()
    pool=[r for r in rows if r["split"]=="B" and r["source_id"] not in used]
    random.Random(208025).shuffle(pool)
    for row in pool:
        data=aligned_reference(row)
        if data is not None:return row,data
    raise RuntimeError("No eligible independently measured opposing bends")


def encode_frozen(train_words,vocabulary,new_text,cached,encoder,dev,ncomp):
    # Rebuild PCA from the original inputs only. Check all training embeddings against disk.
    unique=sorted(set(vocabulary));emb=dict(zip(unique,text_vectors(unique,encoder,dev)))
    tr=np.stack([emb[w] for w in train_words]);mean=tr.mean(0)
    _,s,v=np.linalg.svd(tr-mean,full_matrices=False);k=min(ncomp,int((s>s[0]*1e-4).sum()))
    factor=np.maximum(s[:k]/np.sqrt(len(tr)),.012)
    def project(raw):return ((raw-mean)@v[:k].T/factor).astype("float32")
    np.testing.assert_allclose(project(tr),cached,atol=.00015,rtol=.00015)
    return torch.from_numpy(project(text_vectors([new_text],encoder,dev)))


def match(measured,truth):
    """Assign only bends with the correct turn sign and approximate approach/departure headings."""
    found={}
    for i,g in enumerate(truth):
        for j,m in enumerate(measured):
            if j in found.values() or g["yaw"]*m["yaw"]<=0:continue
            def gap(key):
                a=np.array(g[key])[[0,2]];b=np.array(m[key])[[0,2]]
                return np.rad2deg(np.arccos(np.clip(a@b/max(1e-9,np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))
            if gap("incoming")<=55 and gap("outgoing")<=55:found[i]=j;break
    if len(found)==2 and found[0]>=found[1]:return {}
    return found


def main():
    torch.set_num_threads(2)
    manifest=json.loads((ROOT/"split.json").read_text(encoding="utf-8"))
    row,(geom,reference,bends,directions)=choose(manifest)
    route=f"The camera travels {directions[0]}, then turns and travels {directions[1]}, then turns again and travels {directions[2]}."
    tempo="Reach the first bend at 20% of the shot and the second bend at 80% of the shot."
    ck=torch.load(ROOT/"first_seed_models.pt",map_location="cpu",weights_only=True)
    prot=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))
    routes=[r["route"] for r in manifest]
    dev="cuda" if torch.cuda.is_available() else "cpu"
    encoder,_=clip.load(str(CLIP_WEIGHTS),device=dev,jit=False)
    with np.load(ROOT/"text_features.npz") as f:
        r=encode_frozen(routes[:120],routes,route,f["route"][:240:2],encoder,dev,32)
        index=[next(i for i,it in enumerate(prot["items"][:240]) if it["label"]==label) for label in WORDS]
        t=encode_frozen(list(WORDS.values()),list(WORDS.values()),tempo,f["tempo"][index],encoder,dev,3)
    res=dict(clip=row["clip_id"],source=row["source_id"],original_caption=row["movement"],directions=directions,
             route=route,tempo=tempo,targets=TARGETS,rule_single_time=prot["rule_times"]["very_early"],seed=ck["seed"],
             truth=bends,reference=reference.tolist(),reference_measured=analyse(reference[:,:3]),conditions={})
    reference_corners=np.array([event["xyz"] for event in bends])
    target_frames=[int(round(t*(len(TIME)-1))) for t in TARGETS]
    res["position_error_definition"]="3-D distance from generated position at requested time to reference corner, in units of full reference route length."
    for name in METHODS:
        net=Model(name,r.shape[1],t.shape[1]).eval();net.load_state_dict(ck["states"][name])
        with torch.inference_mode():
            generated,_,learned_clock=net(r,t)
            if name=="ds":
                direct=interpolate(generated,grid_like(generated,generated.size(1)),grid_like(generated,len(TIME)))
                implied_clock=trans_arc(direct)
            for cond,shape in [("text_only",generated),("fixed_path",torch.tensor(geom[None],dtype=torch.float32))]:
                if name=="ds":
                    # Use native equal-time decoding for inference. Only the diagnostic transfers its observed pace.
                    u=implied_clock
                    prediction=direct if cond=="text_only" else interpolate(shape,trans_arc(shape),u)
                    origin="Cumulative 3-D distance on the directly decoded trajectory, normalized by its total travel."
                else:
                    u=rule_curve(shape,[{"label":"very_early"}],prot["rule_times"]) if name=="arc_rule" else learned_clock
                    prediction=interpolate(shape,trans_arc(shape),u)
                    origin="Single-anchor rule." if name=="arc_rule" else "Learned clock."
                poses=prediction[0].numpy()
                assert np.isfinite(poses).all() and np.allclose(np.linalg.norm(poses[:,3:],axis=-1),1,atol=2e-5)
                clock=u[0].numpy()
                assert np.all(np.diff(clock)>=-1e-7) and np.allclose(clock[[0,-1]],[0,1],atol=1e-6)
                measured=analyse(poses[:,:3]);indices=match(measured,bends)
                matched=[measured[indices[i]]["time"] if i in indices else None for i in range(2)]
                errors=np.linalg.norm(poses[target_frames,:3]-reference_corners,axis=1)
                res["conditions"].setdefault(cond,{})[name]=dict(poses=poses.tolist(),measured=measured,
                    matches=matched,rule_anchor_u=corner(shape[0,:,:3].numpy())["u"] if name=="arc_rule" else None,
                    clock=clock.tolist(),clock_source=origin,position_errors_at_targets=errors.tolist())
    print(res["clip"],directions,[(round(b["u"],3),round(b["yaw"],1)) for b in bends])
    for cond,methods in res["conditions"].items():
        for name,result in methods.items():
            print(cond,name,"detected",[(round(b["time"],3),round(b["yaw"],1)) for b in result["measured"]],
                  "matched",result["matches"],"position errors",np.round(result["position_errors_at_targets"],3))
    (OUT/"four_methods.json").write_text(json.dumps(res,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")


if __name__=="__main__":main()
