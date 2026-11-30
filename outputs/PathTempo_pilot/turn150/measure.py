"""Score released outputs without using the target bend to detect a predicted bend."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from turn_data import ROOT,TARGET,corner,clear

LABELS={"ds":"时间 DirSpeed","ds_retime":"DirSpeed 后调速","arc_rule":"弧长 DirSpeed＋规则","joint":"Path–Tempo 联合"}
METHOD=list(LABELS)
COLORS={"ds":"#886b93","ds_retime":"#23649a","arc_rule":"#9c751e","joint":"#bd593e"}


def pack(v):
    return {k:(x.tolist() if isinstance(x,np.ndarray) else x) for k,x in v.items()
            if k not in {"approach","departure"}}


def plot(meta,protocol,preds,events,gold,*,target_times=TARGET,figure_file=None,example_file=None):
    seed=protocol["seeds"][0]
    fig,axes=plt.subplots(2,4,figsize=(13.6,7.5),sharex=True,sharey=True)
    allpoints=[preds["ref"][0,:,:3],preds["ref"][1,:,:3]]
    for name in METHOD:allpoints.extend(list(preds[f"{name}_{seed}"][:2,:,:3]))
    cloud=np.vstack(allpoints)
    lo=cloud.min(axis=0);hi=cloud.max(axis=0)
    width=max(hi[0]-lo[0],hi[2]-lo[2],.25)*1.18
    mx=(hi[0]+lo[0])/2;my=-(hi[2]+lo[2])/2
    example={}
    for j,name in enumerate(METHOD):
        example[name]=[]
        for i,label in enumerate(meta["tempos"]):
            ax=axes[i,j];ref=preds["ref"][i];m=preds[f"{name}_{seed}"][i]
            c=events[name][0][i];true=gold["at"];pred=np.asarray(c["corner"]["at"])
            ax.plot(ref[:,0],-ref[:,2],"--",color="#494f54",lw=1.6,zorder=1)
            ax.plot(m[:,0],-m[:,2],color=COLORS[name],lw=2.3,zorder=2)
            ax.scatter(true[0],-true[2],s=90,facecolor="white",edgecolor="#343c40",marker="D",zorder=3)
            if c["valid"]:
                ax.scatter(pred[0],-pred[2],s=45,c=COLORS[name],marker="o",zorder=4)
                msg=f"转弯 {c['corner']['time']:.1%}  ·  位置误差 {c['raw_position']:.0%}"
            else:msg="未检出合格的同向转弯"
            ax.scatter([0],[0],s=37,marker="+",c="#222",zorder=5)
            # The yellow cross is the actual model position at the requested event time.
            at=int(round(target_times[label]*(len(m)-1)))
            ax.scatter(m[at,0],-m[at,2],marker="x",s=48,c="#e5a21c",zorder=6,linewidths=2)
            ax.set_title(LABELS[name] if i==0 else "",color=COLORS[name],fontsize=13)
            ax.text(.025,.965,msg,transform=ax.transAxes,va="top",fontsize=9,
                    bbox=dict(fc="white",ec="none",alpha=.85,pad=1))
            ax.set(aspect="equal",xlim=(mx-width/2,mx+width/2),ylim=(my-width/2,my+width/2))
            ax.grid(alpha=.15)
            if j==0:ax.set_ylabel(f"要求在 {target_times[label]:.0%} 转弯\n向前（−Z）")
            if i==1:ax.set_xlabel("向右（X）")
            example[name].append({"tempo":label,"target":target_times[label],"valid":c["valid"],
                                  "detected":c["corner"],"trajectory_xyz_quat_xyzw":m.tolist()})
    legend=[Line2D([],[],color="#494f54",ls="--",label="重建参考路线"),
            Line2D([],[],color="#637987",lw=2,label="模型预测路线"),
            Line2D([],[],color="#343c40",mfc="white",marker="D",ls="",label="参考拐角"),
            Line2D([],[],color="#637987",marker="o",ls="",label="预测拐角"),
            Line2D([],[],color="#e5a21c",marker="x",ls="",label="要求转弯时模型所在位置")]
    fig.suptitle(f"同一个测试镜头，两种转弯时刻　 {meta['clip_id']}　·　种子 {seed}",fontsize=16)
    fig.legend(handles=legend,loc="lower center",ncol=5,frameon=False)
    fig.subplots_adjust(bottom=.14,top=.88,wspace=.12,hspace=.20)
    fig.savefig(figure_file or ROOT/"actual_turn.png",dpi=150,bbox_inches="tight");plt.close(fig)
    (example_file or ROOT/"example.json").write_text(json.dumps(dict(clip=meta,seed=seed,
                  true_corner=pack(gold),reference=preds["ref"][:2].tolist(),models=example),
                  ensure_ascii=False),encoding="utf-8")


def main():
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    prot=json.loads((ROOT/"protocol.json").read_text());seeds=prot["seeds"]
    full=json.loads((ROOT/"split.json").read_text());routes=full[120:]
    rows=prot["items"][240:];preds=np.load(ROOT/"predictions.npz")
    original=np.load(ROOT/"routes.npz")["geometry"]
    gold=[corner(g[:,:3]) for g in original]
    assert len(routes)==30 and len(rows)==60 and len(set(r["source_id"] for r in full))==150
    assert all(clear(c,True) for c in gold)
    nat=[corner(m[:,:3]) for m in preds["ref"]]
    assert all(clear(c,False) and c["family"]==it["family"] and abs(c["time"]-TARGET[it["label"]])<=.035
               for c,it in zip(nat,rows))
    events={};scores={};summary={};passes={}
    for name in METHOD:
        events[name]=[];vals=[];success=[]
        for s in seeds:
            run=[]
            for it,seq in zip(rows,preds[f"{name}_{s}"]):
                c=corner(seq[:,:3]);ref=gold[it["index"]]
                ok=bool(clear(c,False) and c["family"]==it["family"])
                pos=float(np.linalg.norm(c["at"]-ref["at"])/ref["length"])
                dt=abs(c["time"]-TARGET[it["label"]])
                run.append(dict(valid=ok,raw_position=pos,raw_time=dt,corner=pack(c),
                                time=dt if ok else 1.,position=pos if ok else 1.,
                                success=bool(ok and pos<=.15 and dt<=.10)))
            events[name].append(run)
            vals.append([[e["time"],e["position"]] for e in run])
            success.append([run[i]["success"] and run[i+1]["success"] for i in range(0,60,2)])
        a=np.array(vals);paired=a.reshape(len(seeds),30,2,2).mean(axis=(0,2))
        scores[name]=paired;passes[name]=np.array(success)
        flat=[e for run in events[name] for e in run]; valid=[e for e in flat if e["valid"]]
        drifts=[];dts=[];directed=[]
        for run in events[name]:
            for j in range(30):
                pre,post=run[2*j:2*j+2]
                if pre["valid"] and post["valid"]:
                    drifts.append(np.linalg.norm(np.array(pre["corner"]["at"])-post["corner"]["at"])/gold[120+j]["length"])
                    change=post["corner"]["time"]-pre["corner"]["time"]
                    dts.append(change);directed.append(change>0)
        summary[name]=dict(time=float(paired[:,0].mean()),position=float(paired[:,1].mean()),
           valid=len(valid),of=len(flat),valid_only=[float(np.mean([e[k] for e in valid])) for k in ["raw_time","raw_position"]] if valid else None,
           joint_success=int(passes[name].sum()),routes_majority=int((passes[name].sum(0)>=2).sum()),
           valid_edit_pairs=len(drifts),edit_corner_drift=float(np.mean(drifts)) if drifts else None,
           edit_timing_direction_correct=int(sum(directed)),
           per_seed=a.mean(axis=1).tolist())
    a,b="joint","ds_retime"
    v=scores[a]-scores[b]
    # Resample complete sources within handedness. Do not treat timing edits or seeds as independent.
    rng=np.random.default_rng(93170)
    groups=[np.where([r["family"]==family for r in routes])[0] for family in ["positive","negative"]]
    boots=np.hstack([rng.choice(g,(5000,len(g)),replace=True) for g in groups])
    ci=np.quantile(v[boots].mean(1),[.025,.975],axis=0)
    va=[x for run in events[a] for x in run];vb=[x for run in events[b] for x in run]
    common=[(x,y) for x,y in zip(va,vb) if x["valid"] and y["valid"]]
    common_mean={mn:[float(np.mean([p[ii][k] for p in common])) for k in ["raw_time","raw_position"]]
                 for ii,mn in enumerate([a,b])} if common else {}
    differences=passes[a].mean(0)-passes[b].mean(0)
    comparison={"joint_minus_post":v.mean(0).tolist(),"paired_source_ci95":ci.tolist(),
                "joint_better_shots":(v<0).sum(0).tolist(),"both_valid_predictions":len(common),
                "means_when_both_valid":common_mean,"joint_success_difference":float(differences.mean()),
                "joint_success_ci95":np.quantile(differences[boots].mean(1),[.025,.975]).tolist()}
    res=dict(summary=summary,comparison=comparison,events=events,ref_timings=[c["time"] for c in nat],
             actual_reference_time_error=float(np.mean([abs(c["time"]-TARGET[it["label"]]) for c,it in zip(nat,rows)])))
    (ROOT/"results.json").write_text(json.dumps(res,allow_nan=False),encoding="utf-8")
    print(json.dumps({"methods":summary,"comparison":comparison},indent=2),flush=True)
    plot(routes[0],prot,preds,events,gold[120])


if __name__=="__main__":main()
