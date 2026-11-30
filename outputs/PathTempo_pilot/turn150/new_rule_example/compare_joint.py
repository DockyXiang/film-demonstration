"""Compare the archived rule and joint checkpoints on the exact previously displayed shot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from run import ROOT, TIME, TARGET, Model, corner, clear, read, progress, rule_curve, trans_arc, interpolate

OUT=Path(__file__).resolve().parent
NAMES={"arc_rule":"规则组","joint":"Path–Tempo"}
COLORS={"arc_rule":"#21718c","joint":"#b95532"}


def main():
    torch.set_num_threads(2)
    prev=json.loads((OUT/"result.json").read_text(encoding="utf-8"))
    split=json.loads((ROOT/"split.json").read_text(encoding="utf-8"))
    prot=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))
    geom,_,gold,route=read({"clip_id":prev["clip"]})
    assert route==prev["route"] and all(r["source_id"]!=prev["source"] for r in split)
    labels=[row["label"] for row in prev["outputs"]]
    ref_curves=[progress(np.array(row["reference_xyz_quat_xyzw"])[:,:3])[0] for row in prev["outputs"]]
    with np.load(ROOT/"text_features.npz") as features:
        items=prot["items"][:240]
        ri=next(i for i,row in enumerate(items) if split[row["index"]]["route"]==route)
        ti=[next(i for i,row in enumerate(items) if row["label"]==label) for label in labels]
        r=torch.tensor(features["route"][[ri,ri]])
        t=torch.tensor(features["tempo"][ti])
    ck=torch.load(ROOT/"first_seed_models.pt",map_location="cpu",weights_only=True)
    assert ck["seed"]==prev["seed"]
    result={"clip":prev["clip"],"source":prev["source"],"route":route,"seed":ck["seed"],
            "reference_corner_u":gold["u"],"outputs":{},
            "speed_measure":"Measure normalized 3-D translation progress on output poses. Report mean slopes on the 5% of shot duration immediately before and after the detected bend."}
    curves={};shapes={}
    for name in NAMES:
        model=Model(name,r.shape[1],t.shape[1]).eval()
        model.load_state_dict(ck["states"][name])
        with torch.inference_mode():
            shape,_,u=model(r,t)
            if name=="arc_rule":
                u=rule_curve(shape,[{"label":k} for k in labels],prot["rule_times"])
            pred=interpolate(shape,trans_arc(shape),u).numpy()
        assert np.allclose(np.linalg.norm(pred[:,:,3:],axis=-1),1,atol=2e-5)
        assert torch.equal(shape[0],shape[1])
        shapes[name]=shape[0,:,:3].numpy()
        outputs=[]
        for i,(label,m) in enumerate(zip(labels,pred)):
            if name=="arc_rule":
                np.testing.assert_allclose(m,prev["outputs"][i]["predicted_xyz_quat_xyzw"],atol=1e-6,rtol=0)
            c=corner(m[:,:3]);p,_=progress(m[:,:3]);curves[(name,i)]=p
            tau=c["time"];dt=.05
            assert dt<=tau<=1-dt
            around=np.interp([tau-dt,tau,tau+dt],TIME,p)
            outputs.append(dict(label=label,target=TARGET[label],measured_time=tau,
                abs_time_error=abs(tau-TARGET[label]),corner_xyz=c["at"].tolist(),
                detected_valid=bool(clear(c,False) and c["family"]==gold["family"]),
                position_error_over_reference_travel=float(np.linalg.norm(c["at"]-gold["at"])/gold["length"]),
                measured_corner_u=c["u"],tempo_mae=float(np.mean(np.abs(p-ref_curves[i]))),
                normalized_speed_before_after=(np.diff(around)/dt).tolist(),predicted_xyz_quat_xyzw=m.tolist()))
        drift=float(np.linalg.norm(np.subtract(outputs[0]["corner_xyz"],outputs[1]["corner_xyz"]))/gold["length"])
        result["outputs"][name]={"cases":outputs,"spatial_drift":drift}
    (OUT/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout="constrained")
    ax=axes[0]
    ax.plot(geom[:,0],-geom[:,2],"--",lw=1.8,color="#4c5358",label="参考轨迹")
    ax.scatter(gold["at"][0],-gold["at"][2],s=52,marker="D",facecolor="white",edgecolor="#444",zorder=5)
    ax.scatter(0,0,marker="+",color="#333",s=58,zorder=4)
    for name in NAMES:
        path=shapes[name];c=result["outputs"][name]["cases"][0]["corner_xyz"]
        ax.plot(path[:,0],-path[:,2],lw=2.5,color=COLORS[name],label=NAMES[name])
        ax.scatter(c[0],-c[2],s=42,color=COLORS[name],zorder=4)
    ax.legend(frameon=False,fontsize=9)
    ax.set(title="参考路线与两组预测（俯视）",xlabel="向右（X）",ylabel="向前（−Z）",aspect="equal")
    for i,(ax,label) in enumerate(zip(axes[1:],labels)):
        ax.plot(TIME,ref_curves[i],"--",lw=1.6,color="#626a6d")
        ax.axvline(TARGET[label],color="#929596",lw=1,ls=":")
        for name in NAMES:
            p=curves[(name,i)];c=result["outputs"][name]["cases"][i]
            ax.plot(TIME,p,color=COLORS[name],lw=2.3)
            ax.scatter(c["measured_time"],np.interp(c["measured_time"],TIME,p),s=47,color=COLORS[name],zorder=4)
        ax.set(title=("早转" if i==0 else "晚转")+f"　目标 {TARGET[label]:.0%}",
               xlabel="镜头时间",ylabel="累计路程 / 全程",xlim=(0,1),ylim=(0,1.01))
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.grid(alpha=.18);ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"同一个新镜头的规则组与 Path–Tempo　 {prev['clip']}　·　圆点为实测拐角",fontsize=15)
    fig.savefig(OUT/"rule_vs_path_tempo.png",dpi=160,bbox_inches="tight");plt.close(fig)
    for name,v in result["outputs"].items():
        print(name,"drift",v["spatial_drift"])
        for c in v["cases"]:print({k:v for k,v in c.items() if k!="predicted_xyz_quat_xyzw"})


if __name__=="__main__":main()
