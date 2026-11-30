"""Select paired-rollout pilot checkpoints on feedback sources, then score the held-out cohort."""
import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
import sys

sys.path.append(str(Path(__file__).resolve().parents[4]))
from writer_lock import lock_writer

OUT = Path(__file__).resolve().parent
FOLLOW = OUT.parent
spec = importlib.util.spec_from_file_location("historical_validation", FOLLOW / "rotation_anchor/validation_eval/evaluate.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
cal, ev, val = old.cal, old.ev, old.val
STAGES = ("step128", "step256")
LIMITS = dict(f1=.005, coverage=.005, clatr_clip=.5, clatr_fid_relative=.05)
START = FOLLOW / "event/training/round1/models/adapter.pt"


def protocol():
    data = dict(alpha=.5, seed_count=3, geometry="mean of three paired costs, one strict vote per shot",
                lower_mean_required=True, margins=LIMITS, against="original GenDoP",
                stage_selection="step128 or step256. Fewest failures among four tolerances and lower mean geometry, "
                "then most wins, lower mean cost, earlier stage. Zero failures required for an eligible candidate.",
                coverage_and_f1_units="absolute on [0,1]", clatr_clip_units="absolute score",
                fid_limit="1.05 times the local frozen baseline", target_win_fraction=.70,
                held_roots=list(val.ROOTS), feedback_roots="paired_win.baselines.reference_seed(clip_id,repeat=0,1,2)",
                evaluator_sha256=old.enc.HASH, evaluator_seed=old.enc.RNG_SEED, first_draw_paper=True,
                source_checkpoint_sha256=ev.digest(START), backbone=ev.BACKBONE)
    path = OUT / "eval_protocol.json"
    if path.exists() and data != cal.read(path):
        raise ValueError("Evaluation protocol has changed")
    ev.save(path, data)
    return val.hash_json(data)


def feedback():
    a,b,held = cal.partition()
    cohort = cal.read(OUT / "cohort.json")
    by_id = {r["clip_id"]:r for r in b}
    rows = sorted((by_id[k] for k in cohort["B_select"]), key=lambda r:r["clip_id"])
    ids = [r["clip_id"] for r in rows]
    assert len(ids)==len(set(ids))==256 and len(set(cohort["B_meta"]))==256
    sources = {r["source_id"] for r in rows}
    assert sources.isdisjoint(by_id[k]["source_id"] for k in cohort["B_meta"])
    assert sources.isdisjoint(r["source_id"] for r in a+held)
    seeds = np.asarray([[cal.refs.reference_seed(k,j) for j in range(3)] for k in ids], dtype=np.int64)
    return rows, ids, seeds


def checkpoints():
    complete = cal.read(OUT / "train_complete.json")
    assert complete["state"] == "complete"
    paths = dict(baseline=None,start=START)
    for stage in STAGES:
        paths[stage] = OUT / "models" / stage / "adapter.pt"
        assert ev.digest(paths[stage]) == complete["stages"][stage]["adapter_sha256"]
    return paths


def sample_feedback(rows,ids,seeds,paths,hashes,tag):
    model = ev.july.old.build_model(geometry_token_offset=0)
    assert not any(p.requires_grad for p in model.parameters())
    pixels, truth = [], []
    for key in ids:
        with np.load(ev.DATA / "features" / (key+".npz")) as d:
            pixels.append(d["visual"])
            truth.append(d["c2w"])
    pixels = torch.from_numpy(np.stack(pixels)).cuda()
    arms = {}
    for arm,path in paths.items():
        adapter = None
        if path is not None:
            src = ev.july.load_adapter(path).eval()
            adapter = cal.cl.scaled_adapter(src,.5).eval()
            cal.cl.check_scaling(src,adapter,.5)
            adapter = adapter.cuda()
        costs,poses = np.empty((len(rows),3)),{}
        for start in range(0,len(rows),cal.BATCH):
            sl = slice(start,start+cal.BATCH)
            batch = rows[sl]
            for j in range(3):
                dest = OUT / "feedback" / arm / f"draw{j}" / f"{start:06}.npz"
                if not dest.is_file():
                    seqs = ev.july.rollout(model,[r["movement"] for r in batch],seeds[sl,j].tolist(),
                                           "july",adapter,pixels[sl] if adapter is not None else None)
                    lengths = np.asarray([len(s) for s in seqs],dtype=np.int16)
                    native = np.full((len(batch),301),-1,dtype=np.int16)
                    for row,seq in zip(native,seqs,strict=True):
                        row[:len(seq)] = seq
                    measures = [cal.metric(seq,ref,True) for seq,ref in zip(seqs,truth[sl],strict=True)]
                    cal.cl.atomic_npz(dest,tag=tag,checkpoint=hashes[arm],ids=ids[sl],seeds=seeds[sl,j],
                                      costs=measures,native=native,lengths=lengths)
                with np.load(dest,allow_pickle=False) as d:
                    assert str(d["tag"])==tag and str(d["checkpoint"])==hashes[arm]
                    np.testing.assert_array_equal(d["ids"],ids[sl])
                    np.testing.assert_array_equal(d["seeds"],seeds[sl,j])
                    costs[sl,j] = d["costs"]
                    if j == 0:
                        for k,seq,n in zip(ids[sl],d["native"],d["lengths"],strict=True):
                            assert 0 < n <= 301 and np.all(seq[n:]==-1) and np.all((seq[:n]>=0)&(seq[:n]<260))
                            poses[k] = ev.july.decode(seq[:n],"july")
            ev.save(OUT/"feedback/progress.json",dict(arm=arm,shots=start+len(batch),total=len(rows)))
        assert np.isfinite(costs).all() and len(poses)==len(rows)
        arms[arm] = costs,poses
        print("Feedback rollout", arm, float(costs.mean()), flush=True)
    return arms


def paper_scores(rows,arms,hashes,folder,prior=None):
    status = {r["clip_id"]:{a:poses[r["clip_id"]][1] for a,(_,poses) in arms.items()} for r in rows}
    accepted = {"valid","early_eos_or_wrong_length"}
    keep = [r for r in rows if set(status[r["clip_id"]].values())<=accepted]
    assert len(keep) >= 20
    reuse = prior is not None and val.hash_json([r["clip_id"] for r in keep]) == prior["included_shot_ids_sha256"]
    new_hashes = {a:h for a,h in hashes.items() if not reuse or a not in ("baseline","event")}
    def prediction(arm,key,weight):
        assert hashes[arm] == weight
        return arms[arm][1][key]
    result,fallback = old.encode_set(keep,new_hashes,status,prediction,ev.reference,folder)
    if reuse:
        for a in ("baseline","event"):
            result[a],fallback[a] = prior["methods"][a],prior["fallback_counts"][a]
    return dict(methods=result,scored=len(keep),sources=len({r["source_id"] for r in keep}),
                fallback=fallback,excluded={k:v for k,v in status.items() if not set(v.values())<=accepted},
                included_sha256=val.hash_json([r["clip_id"] for r in keep]),reused_archived_scores=reuse)


def summarize(arms,four):
    base = arms["baseline"][0]
    ref = four["baseline"]
    tol = {k:LIMITS[k] for k in ("f1","coverage","clatr_clip")}
    tol["clatr_fid"] = LIMITS["clatr_fid_relative"]*ref["clatr_fid"]
    methods = {}
    for a,(costs,_) in arms.items():
        wins = int((costs.mean(1)<base.mean(1)).sum())
        deltas = {k:(ref[k]-v if k=="clatr_fid" else v-ref[k]) for k,v in four[a].items()}
        fails = [k for k,v in deltas.items() if v < -tol[k]]
        if not costs.mean()<base.mean():
            fails.append("mean_geometry")
        methods[a] = dict(**four[a],mean_cost=float(costs.mean()),strict_shot_wins=wins,
                          shot_win_fraction=wins/len(base),strict_four_no_regression=all(x>=0 for x in deltas.values()),
                          passed_gate=not fails,failed=fails,delta_mean_cost=float((costs-base).mean()))
    return methods


def select(p):
    rows,ids,seeds = feedback()
    paths = checkpoints()
    hashes = {a:ev.digest(path) if path else ev.weights("baseline")[1] for a,path in paths.items()}
    tag = val.hash_json([p,ids,seeds.tolist(),hashes])
    record = OUT/"selection.json"
    if record.exists():
        saved = cal.read(record)
        assert saved["tag"]==tag and saved["deployment_sha256"]==ev.digest(OUT/"selected_adapter_alpha05.pt")
        assert saved["feedback_scores_sha256"]==ev.digest(OUT/"feedback/scores.json")
        return
    arms=sample_feedback(rows,ids,seeds,paths,hashes,tag)
    torch.cuda.empty_cache()
    four=paper_scores(rows,arms,hashes,OUT/"feedback")
    methods=summarize(arms,four["methods"])
    winner=min(STAGES,key=lambda a:(len(methods[a]["failed"]),-methods[a]["strict_shot_wins"],methods[a]["mean_cost"],STAGES.index(a)))
    scores_file=OUT/"feedback/scores.json"
    ev.save(scores_file,dict(tag=tag,shots=len(ids),sources=len({r["source_id"] for r in rows}),methods=methods,paper=four))
    deployed=OUT/"selected_adapter_alpha05.pt"
    cal.cl.finish_half(paths[winner],deployed,"paired3_pilot")
    ev.save(record,dict(tag=tag,protocol_sha256=p,stage=winner,eligible=methods[winner]["passed_gate"],
                        checkpoint=str(paths[winner]),checkpoint_sha256=hashes[winner],deployment_sha256=ev.digest(deployed),
                        feedback_scores_sha256=ev.digest(scores_file)))
    print("Selected",winner,methods[winner],flush=True)


def validate(p):
    selection=cal.read(OUT/"selection.json")
    path=checkpoints()[selection["stage"]]
    assert selection["protocol_sha256"]==p and selection["checkpoint_sha256"]==ev.digest(path)
    assert selection["feedback_scores_sha256"]==ev.digest(OUT/"feedback/scores.json")
    assert selection["deployment_sha256"]==ev.digest(OUT/"selected_adapter_alpha05.pt")
    folder=OUT/"validation"
    folder.mkdir(exist_ok=True)
    output=OUT/"summary.json"
    select_hash=ev.digest(OUT/"selection.json")
    if output.exists():
        saved=cal.read(output)
        assert saved["selection_sha256"]==select_hash and saved["protocol_sha256"]==p
        report(saved)
        return
    cal.run(argparse.Namespace(stage="validation",checkpoint=path,alpha=.5),folder,False)
    rows,seeds,baseline,padding=cal.data(False)
    assert padding==0 and len(rows)==1321
    ids=[r["clip_id"] for r in rows]
    sources=[r["source_id"] for r in rows]
    prior=cal.read(old.PAPER/"scores.json")
    files=dict(baseline=old.PAPER/"baseline_native.npz",event=FOLLOW/"validation/event/results.npz",pilot=folder/"results.npz")
    fingerprints={a:ev.digest(f) for a,f in files.items()}
    assert fingerprints["pilot"]==cal.read(folder/"summary.json")["results_sha256"]
    assert all(fingerprints[a]==prior["generation_file_sha256"][a] for a in ("baseline","event"))
    assert prior["seeds_sha256"]==val.hash_json(seeds[:,0].tolist()) and prior["model_sha256"]==old.enc.HASH
    assert prior["evaluator_seed"]==old.enc.RNG_SEED and prior["sample_root"]==val.ROOTS[0]
    arms={a:old.read_rollouts(a,f,ids,seeds,sources,baseline) for a,f in files.items()}
    hashes={a:prior["raw_checkpoints"][a] for a in ("baseline","event")}
    hashes["pilot"]=selection["checkpoint_sha256"]
    paper=paper_scores(rows,arms,hashes,folder,prior)
    methods=summarize(arms,paper["methods"])
    stats=val.statistics(np.stack([arms[a][0] for a in ("baseline","event","pilot")]),sources,val.ROOTS)
    target=math.ceil(.70*len(ids))
    pilot=methods["pilot"]
    result=dict(protocol_sha256=p,selection_sha256=select_hash,stage=selection["stage"],selection_eligible=selection["eligible"],
                valid_eligible=pilot["passed_gate"],target_wins=target,target_reached=pilot["strict_shot_wins"]>=target,
                passes_all_on_validation=pilot["passed_gate"] and pilot["strict_shot_wins"]>=target,
                delta_wins_vs_event=pilot["strict_shot_wins"]-methods["event"]["strict_shot_wins"],
                gap_to_target=target-pilot["strict_shot_wins"],shots=len(ids),sources=len(set(sources)),roots=list(val.ROOTS),
                fingerprints=fingerprints,methods=methods,paper=paper,against_baseline=stats["pairs"]["paired_baseline"],
                against_event=stats["pairs"]["paired_previous"],checkpoint_sha256=hashes["pilot"])
    ev.save(output,result)
    report(result)


def report(result=None):
    page=OUT/"结果.html"
    if result is None and page.exists():
        return
    body="<h1>三次配对采样小实验</h1><p>原版和适配器在每个镜头使用相同的三个种子，适配器强度为 0.5。每个镜头先平均三次综合误差，再判定胜负。四项论文指标使用第一组种子。</p><p>本次选择检查点的 256 个反馈镜头与本次更新选择器的镜头按来源分开。继承的第一轮权重曾使用整个反馈集，独立验证使用另外 1,321 个镜头。</p>"
    if result is None:
        body+="<p>正在等待训练与正式验证结果。</p>"
    else:
        labels={"baseline":"原版 GenDoP","event":"旧动作对齐版","pilot":"三次配对版"}
        body+=f'<p>正式验证共 {result["shots"]:,} 个镜头，{result["sources"]} 个来源。候选权重在单独的 256 个反馈镜头上选定，选择了第 {result["stage"][4:]} 次更新。</p>'
        body+="<table><tr><th>模型</th><th>平均误差 ↓</th><th>胜场</th><th>胜率 ↑</th><th>F1 ↑</th><th>CLaTr-CLIP ↑</th><th>Coverage ↑</th><th>FID ↓</th></tr>"
        for k in labels:
            x=result["methods"][k]
            votes="基准" if k=="baseline" else str(x["strict_shot_wins"])
            rate="基准" if k=="baseline" else f'{x["shot_win_fraction"]:.2%}'
            body+=f'<tr><td>{labels[k]}</td><td>{x["mean_cost"]:.5f}</td><td>{votes}</td><td>{rate}</td><td>{x["f1"]:.4f}</td><td>{x["clatr_clip"]:.3f}</td><td>{x["coverage"]:.4f}</td><td>{x["clatr_fid"]:.3f}</td></tr>'
        gate="通过" if result["valid_eligible"] else "未通过"
        feedback_gate="通过" if result["selection_eligible"] else "仅入选作诊断"
        strict="是" if result["methods"]["pilot"]["strict_four_no_regression"] else "否"
        complete="达到" if result["passes_all_on_validation"] else "未达到"
        body+=f'</table><p>反馈筛选为「{feedback_gate}」。验证集的四项容差及平均误差门槛为「{gate}」。四项严格持平或改善为「{strict}」。相对旧版的胜场变化为 {result["delta_wins_vs_event"]:+d} 个。70% 需要 {result["target_wins"]} 个胜场，实际与目标相差 {-result["gap_to_target"]:+d} 个。综合判断为「{complete}四项容差、整体误差下降和至少 70% 胜率的全部条件」。</p><p><a href="summary.json">验证统计</a> · <a href="feedback/scores.json">反馈集统计</a></p>'
    body+='<p>与原版相比，F1 和 Coverage 各允许下降 0.005，文本匹配允许下降 0.5，FID 允许上升 5%；平均综合误差必须更低。</p>'
    doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>三次配对采样小实验</title><style>body{max-width:960px;margin:2rem auto;font:16px/1.7 system-ui;color:#21313c}td,th{padding:.4em .8em;border-bottom:1px solid #ddd;text-align:right}table{border-collapse:collapse}</style>'+body+'</html>'
    tmp=page.with_suffix(".html.part")
    tmp.write_text(doc,encoding="utf-8")
    tmp.replace(page)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","select","validate"))
    args=parser.parse_args()
    with (OUT/"eval.lock").open("a+b") as lock:
        if lock.seek(0,2)==0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        lock_writer(lock.fileno())
        tag=protocol()
        if args.stage=="prepare":
            report()
            if (OUT/"cohort.json").is_file():
                feedback()
            print("Locked evaluation protocol",tag,flush=True)
        elif args.stage=="select":
            select(tag)
        else:
            validate(tag)
