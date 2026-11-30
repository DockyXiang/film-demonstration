"""Unseen numeric commands on the same shot, with the old two-bin rule held fixed."""
import argparse
import json

import clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from run import OUT, ROOT, TIME, WORDS, Model, clear, corner, interpolate, read, rule_curve, trans_arc
from train_turn import text_vectors
from path_tempo_inputs import CLIP_WEIGHTS

PERCENT = [35, 45, 55, 65]


def tempo_features(cached, items, prompts):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, _ = clip.load(str(CLIP_WEIGHTS),device=dev,jit=False)
    vocab = sorted(WORDS.values())
    raw = dict(zip(vocab, text_vectors(vocab,encoder,dev)))
    training = np.stack([raw[w] for w in WORDS.values()])
    mean = training.mean(0)
    _, singular, basis = np.linalg.svd(training-mean, full_matrices=False)
    scale = np.maximum(singular[:3]/np.sqrt(len(training)), .012)
    def transform(a):
        return ((a-mean)@basis[:3].T/scale).astype(np.float32)
    original = np.stack([cached[next(i for i,row in enumerate(items) if row["label"]==key)] for key in WORDS])
    np.testing.assert_allclose(transform(training),original,atol=1e-4,rtol=1e-4)
    return transform(text_vectors(prompts,encoder,dev))


def main(percent=PERCENT):
    torch.set_num_threads(2)
    prompts = [f"Reach the bend at {p}% of the shot." for p in percent]
    stem = "off_grid" if percent==PERCENT else "off_grid_"+"_".join(map(str,percent))
    prev = json.loads((OUT/"comparison.json").read_text(encoding="utf-8"))
    _,_,gold,route = read({"clip_id":prev["clip"]})
    assert route==prev["route"]
    prot = json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))
    items=prot["items"][:240]
    manifest=json.loads((ROOT/"split.json").read_text(encoding="utf-8"))
    chk=torch.load(ROOT/"first_seed_models.pt",map_location="cpu",weights_only=True)
    with np.load(ROOT/"text_features.npz") as f:
        i=next(i for i,row in enumerate(items) if manifest[row["index"]]["route"]==route)
        r=torch.from_numpy(f["route"][[i]*len(percent)])
        t=torch.from_numpy(tempo_features(f["tempo"],items,prompts))
    bands=["very_early" if target<50 else "very_late" for target in percent]
    out={"clip":prev["clip"],"route":route,"seed":chk["seed"],"prompts":prompts,"target_percent":percent,
         "rule_bands":bands,"rule_times_used":{key:prot["rule_times"][key] for key in bands},"models":{}}
    for name in ["arc_rule","joint"]:
        model=Model(name,r.shape[1],t.shape[1]).eval()
        model.load_state_dict(chk["states"][name])
        with torch.inference_mode():
            shape,_,u=model(r,t)
            if name=="arc_rule":
                u=rule_curve(shape,[{"label":b} for b in bands],prot["rule_times"])
            m=interpolate(shape,trans_arc(shape),u).numpy()
        assert np.isfinite(m).all() and np.allclose(np.linalg.norm(m[:,:,3:],axis=-1),1,atol=2e-5)
        records=[]
        for i,pct in enumerate(percent):
            if name=="arc_rule":
                ix=int(pct>=50)
                np.testing.assert_allclose(m[i],prev["outputs"][name]["cases"][ix]["predicted_xyz_quat_xyzw"],atol=1e-6,rtol=0)
            c=corner(m[i,:,:3])
            records.append(dict(pct=pct,actual=100*c["time"],abs_error_pp=abs(100*c["time"]-pct),
                                valid=bool(clear(c,False) and c["family"]==gold["family"]),
                                position_error_pct=100*float(np.linalg.norm(c["at"]-gold["at"])/gold["length"]),
                                xyz_quat_xyzw=m[i].tolist()))
        out["models"][name]=records
    (OUT/f"{stem}_results.json").write_text(json.dumps(out,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    plot(out,stem)


def plot(out,stem="off_grid"):
    percent=out["target_percent"]
    lo,hi=min(percent)-5,max(percent)+5
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,ax=plt.subplots(figsize=(7.8,4.6),layout="constrained")
    ax.plot([lo,hi],[lo,hi],"--",lw=1.4,color="#666",label="完全按指令转弯")
    for name,lab,col,marker in [("arc_rule","固定两档规则","#247893","s"),("joint","Path–Tempo","#b65332","o")]:
        y=[r["actual"] for r in out["models"][name]]
        if name=="arc_rule":
            if percent[0]<50<=percent[-1]:
                ax.step([percent[0],50,percent[-1]],[y[0],y[-1],y[-1]],where="post",color=col,lw=2.2)
            else:
                ax.plot(percent,y,color=col,lw=2.2)
        ax.plot(percent,y,label=lab,ls="-" if name=="joint" else "",lw=2.3,marker=marker,markersize=7,color=col)
        for x,v in zip(percent,y):
            offset=(3,-14) if name=="arc_rule" and x<50 else (2,8)
            ax.annotate(f"{v:.1f}%",(x,v),xytext=offset,textcoords="offset points",color=col,fontsize=9)
        print(name,[(round(r["actual"],2),r["valid"],round(r["position_error_pct"],2)) for r in out["models"][name]],
              "MAE pp",np.mean([r["abs_error_pp"] for r in out["models"][name]]))
    ax.set(xlim=(lo,hi+2),ylim=(min(18,lo),max(82,hi)),xticks=sorted(set(percent+([50] if lo<50<hi else []))),
           xlabel="指令要求的转弯时刻",ylabel="输出轨迹测得的转弯时刻",
           title="目标转弯时刻与实际转弯时刻　·　"+out["clip"])
    ax.xaxis.set_major_formatter(PercentFormatter(100,0));ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    ax.grid(alpha=.18);ax.legend(frameon=False,loc="upper left");ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/f"{stem}_turns_lines.png",dpi=165,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("percent",type=int,nargs="*")
    values=parser.parse_args().percent or PERCENT
    if sorted(set(values))!=values or not all(0<p<100 for p in values):
        parser.error("Use distinct increasing percentages between 0 and 100.")
    main(values)
