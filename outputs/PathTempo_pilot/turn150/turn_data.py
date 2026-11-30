"""Select independent measured 3-D bends and build the crossed route / timing split."""
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from path_tempo_inputs import SHOTS, read_manifest
TIME=np.linspace(0.,1.,81)
Q=np.linspace(0.,1.,81)
TARGET={"very_early":.25,"early":.38,"late":.62,"very_late":.75}
WORDS={"very_early":"Reach the bend very early in the shot.","early":"Reach the bend somewhat early in the shot.",
       "late":"Reach the bend somewhat late in the shot.","very_late":"Reach the bend very late in the shot."}


def progress(p):
    length=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=-1).cumsum()]
    return length/max(length[-1],1e-10),length[-1]


def interp(p,s,q):
    keep=np.r_[True,np.diff(s)>1e-12]
    return np.stack([np.interp(q,s[keep],c[keep]) for c in p.T],axis=-1)


def corner(p):
    """Fit two 3-D chords at equal spatial density. Event detection never sees the instruction."""
    s,L=progress(p)
    pts=interp(p,s,Q)
    k=np.arange(16,65)
    a,b=pts[k]-pts[0],pts[-1]-pts[k]
    la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
    tiny=1e-10
    # Distance to the segments, not to their infinite extensions.
    av=pts[None]-pts[0];bv=pts[None]-pts[k,None]
    frac_a=np.clip((av*a[:,None]).sum(-1)/(la[:,None]**2+tiny),0,1)
    frac_b=np.clip((bv*b[:,None]).sum(-1)/(lb[:,None]**2+tiny),0,1)
    e=np.where((np.arange(len(Q))[None]<=k[:,None])[:,:,None],
               av-frac_a[:,:,None]*a[:,None],bv-frac_b[:,:,None]*b[:,None])
    loss=(e**2).sum(-1).mean(-1)
    i=int(np.argmin(loss));at=int(k[i]);v=a[i];w=b[i]
    cosine=np.dot(v,w)/max(la[i]*lb[i],tiny)
    h=v[[0,2]];j=w[[0,2]]
    yaw=np.degrees(np.arctan2(h[0]*j[1]-h[1]*j[0],np.dot(h,j)))
    value={"u":float(Q[at]),"at":pts[at],"time":float(np.interp(Q[at],s,np.linspace(0,1,len(s)))),
           "angle":float(np.degrees(np.arccos(np.clip(cosine,-1,1)))),"yaw":float(yaw),
           "fit":float(np.sqrt(loss[i])/max(L,tiny)),"family":"positive" if yaw>0 else "negative",
           "straight":float(min(la[i]/max(L*Q[at],tiny),lb[i]/max(L*(1-Q[at]),tiny))),
           "horizontal":float(min(np.linalg.norm(h)/max(la[i],tiny),np.linalg.norm(j)/max(lb[i],tiny))),
           "approach":v,"departure":w,"length":float(L)}
    return value


def clear(c,strict):
    return (c["length"]>1e-3 and (50 if strict else 35)<=c["angle"]<=(140 if strict else 155)
            and (45 if strict else 30)<=abs(c["yaw"])<=155
            and c["straight"]>=(.89 if strict else .78) and c["horizontal"]>=(.65 if strict else .5)
            and c["fit"]<=(.035 if strict else .06) and .23<=c["u"]<=.77)


def word(v):
    labels=["right","backward and right","backward","backward and left","left",
            "forward and left","forward","forward and right"]
    angle=np.arctan2(v[2],v[0])
    return labels[int(np.floor(angle/(np.pi/4)+.5))%8]


def read(row):
    path=SHOTS/row["clip_id"]/"poses.json"
    raw=np.array([f["transform_matrix"] for f in json.loads(path.read_bytes())["frames"]])
    if len(raw)<40 or not np.isfinite(raw).all() or not np.allclose(np.linalg.det(raw[:,:3,:3]),1,atol=.002):
        return None
    m=np.linalg.solve(raw[0],raw)
    p0=m[:,:3,3]
    p=gaussian_filter1d(p0,1.6,axis=0,mode="nearest")
    p=p-p[0]
    s,L=progress(p)
    if L<.002 or progress(p0)[1]>1.32*L:return None
    p=p/L
    if np.max(np.linalg.norm(p,axis=1))<.2:return None
    c=corner(p)
    if not clear(c,True):return None
    keep=np.r_[True,np.diff(s)>1e-10]
    if keep.sum()<10:return None
    # Orientations follow the same time warp as the positions.
    r=Rotation.from_matrix(m[:,:3,:3]);r_interp=Slerp(s[keep],r[keep])
    geom=np.column_stack((interp(p,s,Q),r_interp(np.clip(Q,s[keep][0],s[keep][-1])).as_quat()))
    native=np.interp(TIME,np.linspace(0,1,len(s)),s)
    geom_c=corner(geom[:,:3])
    if not clear(geom_c,True):return None
    a,b=word(c["approach"]),word(c["departure"])
    if a==b:return None
    text=f"The camera travels {a}, then turns and travels {b}."
    return geom,native,geom_c,text


def pose_at(g,u):
    return np.column_stack((interp(g[:,:3],Q,u),Slerp(Q,Rotation.from_quat(g[:,3:]))(np.clip(u,0,1)).as_quat()))


def tempos(family,split):
    extreme=(family=="positive")==(split=="test")
    return ["very_early","very_late"] if extreme else ["early","late"]


def reference(g,original,c_u,label):
    native_time=np.interp(c_u,original,TIME)
    t=np.interp(TIME,[0,TARGET[label],1],[0,native_time,1])
    u=np.interp(t,TIME,original)
    return pose_at(g,u),u


def main():
    rows=read_manifest()
    old=json.loads((ROOT.parent/"compare120/split.json").read_text(encoding="utf-8"))
    used={r["source_id"] for part in old.values() for r in part}
    manifest=[];geoms=[];native=[]
    for split,original,quota in [("train","A",60),("test","B",15)]:
        pool=[r for r in rows if r["split"]==original]
        random.Random(93170).shuffle(pool)
        counts={"positive":0,"negative":0}
        for row in pool:
            if row["source_id"] in used:continue
            item=read(row)
            if item is None:continue
            g,u,c,text=item
            family=c["family"]
            if counts[family]>=quota:continue
            if split=="test" and text not in {r["route"] for r in manifest if r["split"]=="train"}:continue
            labels=tempos(family,split)
            observed=[corner(reference(g,u,c["u"],label)[0][:,:3]) for label in labels]
            if any(not clear(v,False) or v["family"]!=family or abs(v["time"]-TARGET[label])>.035
                   for v,label in zip(observed,labels)):continue
            meta={k:row[k] for k in ("source_id","clip_id","movement")}
            meta.update(split=split,route=text,family=family,tempos=tempos(family,split),
                        corner_u=c["u"],angle=c["angle"],yaw=c["yaw"],fit=c["fit"],straight=c["straight"])
            counts[family]+=1;used.add(row["source_id"])
            manifest.append(meta);geoms.append(g);native.append(u)
            if min(counts.values())>=quota:break
        print(split,counts,flush=True)
        if min(counts.values())!=quota:raise RuntimeError(f"Insufficient eligible sources in {split}: {counts}")
    assert len({r["source_id"] for r in manifest})==150
    combos=lambda part:{(r["family"],t) for r in manifest if r["split"]==part for t in r["tempos"]}
    assert combos("train").isdisjoint(combos("test"))
    text_pairs=lambda part:{(r["route"],t) for r in manifest if r["split"]==part for t in r["tempos"]}
    assert text_pairs("train").isdisjoint(text_pairs("test"))
    (ROOT/"split.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    np.savez_compressed(ROOT/"routes.npz",geometry=geoms,native_progress=native)


if __name__=="__main__":main()
