"""Apply the original arc_rule checkpoint to the first eligible new source and route prompt."""
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from turn_data import ROOT, TIME, TARGET, WORDS, corner, clear, read, reference, progress
from path_tempo_inputs import read_manifest
from train_turn import Model, rule_curve, trans_arc, interpolate


def select(manifest):
    labels = ("very_early", "very_late")
    train, test = manifest[:120], manifest[120:]
    blocked = {r["source_id"] for r in manifest}
    old = json.loads((ROOT.parent/"compare120/split.json").read_text(encoding="utf-8"))
    blocked.update(r["source_id"] for part in old.values() for r in part)
    eligible_text = {r["route"] for r in train if r["family"]=="positive"}
    eligible_text -= {r["route"] for r in test}
    eligible_text -= {r["route"] for r in train if set(r["tempos"]).intersection(labels)}
    rows = read_manifest()
    rows = [r for r in rows if r["split"]=="B" and r["source_id"] not in blocked]
    random.Random(12022575).shuffle(rows)
    for row in rows:
        item=read(row)
        if item is None:
            continue
        g,native,c,route=item
        if c["family"]!="positive" or route not in eligible_text:
            continue
        refs=[reference(g,native,c["u"],label)[0] for label in labels]
        checks=[corner(tr[:,:3]) for tr in refs]
        if all(clear(v,False) and v["family"]==c["family"] and abs(v["time"]-TARGET[label])<=.035
               for v,label in zip(checks,labels)):
            return row,g,c,route,labels,refs
    raise RuntimeError("No eligible new shot found")


def main():
    torch.set_num_threads(2)
    manifest=json.loads((ROOT/"split.json").read_text(encoding="utf-8"))
    row,g,gold,route,labels,refs=select(manifest)
    prot=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))
    features=np.load(ROOT/"text_features.npz")
    route_index=next(i for i,item in enumerate(prot["items"][:240]) if manifest[item["index"]]["route"]==route)
    tempo_indices=[next(i for i,item in enumerate(prot["items"][:240]) if item["label"]==label) for label in labels]
    ck=torch.load(ROOT/"first_seed_models.pt",map_location="cpu",weights_only=True)
    model=Model("arc_rule",features["route"].shape[1],features["tempo"].shape[1])
    model.load_state_dict(ck["states"]["arc_rule"])
    model.eval()
    with torch.no_grad():
        shape,_,_=model(torch.tensor(features["route"][[route_index,route_index]]),
                        torch.tensor(features["tempo"][tempo_indices]))
        curve=rule_curve(shape,[{"label":label} for label in labels],prot["rule_times"])
        pred=interpolate(shape,trans_arc(shape),curve).numpy()
    assert np.isfinite(pred).all() and np.allclose(np.linalg.norm(pred[:,:,3:],axis=-1),1,atol=2e-5)
    u=corner(shape[0,:,:3].numpy())["u"]
    result={"clip":row["clip_id"],"source":row["source_id"],"route":route,"original_caption":row["movement"],
            "seed":ck["seed"],"reference_angle_degrees":gold["angle"],"reference_corner_progress":gold["u"],
            "rule_shape_corner_progress":u,"selection_seed":12022575,"outputs":[]}
    for label,m,ref in zip(labels,pred,refs):
        c=corner(m[:,:3]); tau=prot["rule_times"][label]
        result["outputs"].append(dict(label=label,prompt=route+" "+WORDS[label],target=TARGET[label],
            table_time=tau,measured_time=c["time"],reference_variant_time=corner(ref[:,:3])["time"],
            detected_valid=clear(c,False) and c["family"]==gold["family"],
            position_error_over_reference_travel=float(np.linalg.norm(c["at"]-gold["at"])/gold["length"]),
            corner_xyz=c["at"].tolist(),relative_speed_before_and_after=[u/tau,(1-u)/(1-tau)],
            predicted_xyz_quat_xyzw=m.tolist(),reference_xyz_quat_xyzw=ref.tolist()))
    d=result["outputs"]
    result["corner_drift_over_reference_travel"]=float(np.linalg.norm(np.array(d[0]["corner_xyz"])-d[1]["corner_xyz"])/gold["length"])
    (OUT/"result.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    print(json.dumps({**{k:v for k,v in result.items() if k!="outputs"},
                      "outputs":[{k:v for k,v in r.items() if "quat" not in k} for r in d]},ensure_ascii=False))
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.1,4.3),layout="constrained")
    colors=["#b44e31","#137d83"]; names=["早转版","晚转版"]
    p=shape[0,:,:3].numpy()
    ax.plot(g[:,0],-g[:,2],"--",color="#565e62",label="DataDoP 参考路径")
    ax.plot(p[:,0],-p[:,2],color="#385476",lw=2,label="规则组共用的预测路径")
    ax.scatter([0],[0],marker="+",color="#222",s=65,label="起点")
    ax.scatter(gold["at"][0],-gold["at"][2],marker="D",facecolor="white",edgecolor="#373838",s=68,label="参考拐角",zorder=4)
    for r,m,color,name in zip(d,pred,colors,names):
        in_path,_=progress(m[:,:3])
        ax.scatter(m[40,0],-m[40,2],color=color,s=55,label=f"{name}半程时的位置",zorder=5)
        bx.plot(TIME,in_path,color=color,lw=2,label=name)
        bx.scatter(r["measured_time"],np.interp(r["measured_time"],TIME,in_path),color=color,zorder=4,s=35)
        bx.axvline(r["target"],color=color,ls=":",alpha=.6)
    pt=d[0]["corner_xyz"]
    ax.scatter(pt[0],-pt[2],marker="s",s=45,color="#385476",label="检测到的预测拐角",zorder=4)
    ax.set(title="换节奏时的空间路线（俯视）",xlabel="向右（X）",ylabel="向前（−Z）",aspect="equal")
    ax.legend(frameon=False,fontsize=8,loc="best")
    bx.set(title="输出位姿测得的路程进度",xlabel="镜头时间",ylabel="累计路程 / 全程",xlim=(0,1),ylim=(0,1))
    bx.xaxis.set_major_formatter(PercentFormatter(1));bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.legend(frameon=False);bx.text(.98,.035,"圆点为检测到的转弯，虚线为目标时刻",transform=bx.transAxes,ha="right",fontsize=9)
    for a in (ax,bx):a.grid(alpha=.18);a.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"新镜头 {row['clip_id']}　·　同一规则的早转与晚转",fontsize=14)
    fig.savefig(OUT/"rule_turn.png",dpi=155,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":main()
