"""Summarize the common-seed, source-held DGCA experiment. All results are local."""
import csv
import html
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABEL = {"current":"当前 DGCA", "mix":"75% 选择器＋25% 均分", "event":"混合权重＋动作对齐"}
STAGES = {"calibration":"反馈集强度校准", "current":"当前 DGCA 验证", "train_mix":"混合权重训练",
          "mix":"混合权重验证", "train_event":"动作对齐训练", "event":"动作对齐验证", "report":"汇总配对结果"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, content):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def table(headers, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)
    return (f"<table><thead><tr>{cells(headers,'th')}</tr></thead><tbody>" +
            "".join(f"<tr>{cells(row,'td')}</tr>" for row in rows) + "</tbody></table>")


def draw_page(state):
    stage = state.get("stage","calibration")
    text = "已完成" if state["state"] == "complete" else f"{STAGES[stage]} · {state['message']}"
    content = [f"<h1>DGCA 逐镜头胜率对照</h1><p>{html.escape(text)}</p>",
               "<p>训练集 19,314 个镜头。强度在外层反馈集的 3,508 个镜头上确定，最终对照使用另外 103 个来源的 1,321 个镜头。每个镜头三个相同种子，先平均误差再计胜。原版 GenDoP 为共同基准。</p>"]
    path = HERE/"calibration/summary.json"
    if path.is_file():
        s = load(path)
        rows = [[f"{v['alpha']:g}", f"{v['shots_won']:,}/{s['shot_count']:,}",
                 f"{v['shot_win_fraction']:.2%}", f"{v['mean_cost']:.5f}"] for v in s["arms"].values()]
        content += ["<h2>反馈集校准</h2>", table(["适配器强度","胜出镜头","胜率","平均综合误差"], rows),
                    f"<p>三组使用相同的入选强度 {s['selected_alpha']:g}。原版平均误差 {s['baseline_mean']:.5f}。</p>"]
    rows = []
    for key,name in LABEL.items():
        path = HERE/f"validation/{key}/summary.json"
        if path.is_file():
            s = load(path)
            v = next(iter(s["arms"].values()))
            rows.append([name, f"{v['shots_won']:,}/{s['shot_count']:,}", f"{v['shot_win_fraction']:.2%}",
                         f"{v['mean_cost']:.5f}", f"{v['single_draw_win_fraction']:.2%}"])
    if rows:
        content += ["<h2>留出验证镜头</h2>", table(["方法","胜出镜头","逐镜头胜率","平均综合误差","单次生成胜率"],rows)]
    final = HERE/"comparison.json"
    if final.is_file():
        final_data = load(final)
        rows = []
        for key, stats in final_data["comparisons"].items():
            lo,hi=stats["shot_win_gain"]["ci95"]
            rows.append([stats["label"],f"{100*stats['shot_win_gain']['mean']:+.2f}",
                         f"[{100*lo:+.2f}, {100*hi:+.2f}]",f"{stats['mean_cost_delta']['mean']:+.5f}"])
        content += [table(["配对比较","对原版的逐镜头胜率增量（百分点）","95% 区间（百分点）","平均误差变化"],rows),
                    "<p>置信区间按视频来源重采样 4,000 次。平局计入分母，严格降低误差算赢。</p>"]
        event_rows=[]
        for arm,events in final_data["event_timing"].items():
            for kind,stats in events.items():
                f1=stats["f1"]
                mae=stats["matched_mean_step_error"]
                event_rows.append([LABEL[arm],{"start":"启动","stop":"停止","turn":"平移转向"}[kind],
                                   f"{f1:.3f}" if f1 is not None else "—", stats["missed"],stats["extra"],
                                   f"{mae:.2f}" if mae is not None else "—"])
        content += ["<h2>启停与转向</h2>",table(["方法","事件","F1","遗漏","多报","匹配事件平均时差（位姿步）"],event_rows),
                    "<p>仅作诊断。相邻位姿的平移或旋转速度越过参考镜头阈值时，按连续状态识别启停。平移方向改变至少 60° 记转向。允许相差三个位姿步，按时间顺序一对一配对，三个种子分别计数。</p>",
                    '<p><a href="per_shot.csv">逐镜头结果 CSV</a> · <a href="comparison.json">完整比较 JSON</a></p>']
    if state["state"] != "complete":
        rows = [[title, "已完成" if k in state.get("completed",[]) else
                 ({"paused":"已暂停","failed":"已停止"}.get(state["state"],"执行中") if k==stage else "待运行")]
                for k,title in STAGES.items()]
        content += ["<h2>进度</h2>",table(["阶段","状态"],rows)]
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>DGCA 逐镜头胜率实验</title><style>body{font:16px/1.65 system-ui,sans-serif;max-width:1050px;'
            'margin:28px auto;padding:0 18px;color:#18333c}h1,h2{line-height:1.25}h2{margin-top:1.7em}'
            'table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid #cfdbdf;'
            'padding:6px 12px;text-align:left}th{background:#eff6f4}a{color:#067a72}</style>' + ''.join(content) + '</html>')
    write(HERE/"进度与结果.html",page)


def summarize():
    from event_metrics import evaluate_sequences
    sys.path.insert(0,str(HERE.parent/"paired_win"))
    import validate_pair as paired
    from pair_data import partition
    calibr = load(HERE/"calibration/summary.json")
    selected = calibr["selected_alpha"]
    ids, sources, seeds, base = (None,)*4
    costs, sequences = {}, {}
    for arm in LABEL:
        directory=HERE/"validation"/arm
        summary=load(directory/"summary.json")
        if paired.ev.digest(directory/"results.npz")!=summary["results_sha256"]:
            raise ValueError(f"Damaged validation bundle: {arm}")
        with np.load(directory/"results.npz",allow_pickle=False) as f:
            if f["alphas"].tolist()!=[selected]:
                raise ValueError("Validation alpha differs from frozen feedback selection")
            if ids is None:
                ids,sources,seeds,base = [f[k] for k in ("ids","sources","seeds","baseline")]
            else:
                for key,ref in (("ids",ids),("sources",sources),("seeds",seeds),("baseline",base)):
                    np.testing.assert_array_equal(f[key],ref)
            costs[arm]=f["costs"]
            sequences[arm]=(f["native"],f["lengths"])
    assert len(ids)==1321 and len(set(sources))==103 and seeds.shape==base.shape==(1321,3)
    # Include the earlier alpha=.5 anchor using precisely its archived holdout seeds.
    import calibrate_strengths as cs
    rows=sorted(partition()[2], key=lambda r:r["clip_id"])
    np.testing.assert_array_equal([r["clip_id"] for r in rows],ids)
    prior_half=cs.cached_holdout(rows,seeds,"paired")
    distinct, groups = np.unique(sources, return_inverse=True)
    draws=np.random.default_rng(20261124014).integers(len(distinct),size=(4000,len(distinct)))
    den=np.bincount(groups)[draws].sum(1)
    def ci(values):
        obs=np.bincount(groups, weights=values)[draws].sum(1)/den
        return {"mean":float(np.mean(values)),"ci95":np.quantile(obs,[.025,.975]).tolist()}
    def compare(new,old,label):
        win_new=new.mean(1)<base.mean(1)
        win_old=old.mean(1)<base.mean(1)
        return dict(label=label,shot_win_gain=ci(win_new.astype(float)-win_old),
                    mean_cost_delta=ci((new-old).mean(1)),head_to_head=ci(new.mean(1)<old.mean(1)))
    pairs={
        "calibration":compare(costs["current"],prior_half,"选定强度 对 原强度 0.5"),
        "mix":compare(costs["mix"],costs["current"],"混合权重 对 当前 DGCA"),
        "event":compare(costs["event"],costs["mix"],"动作对齐 对 固定三段（均用混合权重）"),
        "combined":compare(costs["event"],prior_half,"动作对齐＋混合权重 对 原强度 0.5 的当前 DGCA")}
    columns={"baseline":base,"prior_half":prior_half,**costs}
    per_arm={name:dict(shot_wins=int((v.mean(1)<base.mean(1)).sum()),
                       shot_win=ci(v.mean(1)<base.mean(1)),mean_cost=float(v.mean()),
                       single_draw_win=float((v<base).mean())) for name,v in columns.items()}
    timing=evaluate_sequences(ids,sequences,HERE.parent.parent/"features",paired.ev.july.decode)
    tmp=HERE/"per_shot.csv.part"
    with tmp.open("w",encoding="utf-8-sig",newline="") as out:
        csvout=csv.writer(out)
        csvout.writerow(["clip_id","source_id",*[f"mean_cost_{k}" for k in columns]])
        for i,key in enumerate(ids):
            csvout.writerow([key,sources[i],*[float(v[i].mean()) for v in columns.values()]])
    tmp.replace(HERE/"per_shot.csv")
    write(HERE/"comparison.json",json.dumps(dict(selected_alpha=selected,validation_shots=len(ids),
          sources=len(distinct),seeds_per_shot=3,arms=per_arm,comparisons=pairs,event_timing=timing),indent=2,ensure_ascii=False))


if __name__ == "__main__":
    summarize()
