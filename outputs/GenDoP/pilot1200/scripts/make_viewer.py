"""Create a self-contained 3D viewer from finalized closed-book T rollouts."""
import base64
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("truth", "baseline", "meta", "plain", "uniform")


def align_and_pack(poses, reference):
    aligned = np.linalg.solve(poses[0], poses)
    if reference:
        scale = np.linalg.norm(aligned[:, :3, 3], axis=1).max() + 1e-5
        aligned[:, :3, 3] /= scale
    assert aligned.shape == (30, 4, 4) and np.isfinite(aligned).all()
    assert np.allclose(aligned[0], np.eye(4), atol=1e-5)
    block = np.ascontiguousarray(aligned[:, :3, :], dtype="<f4")
    return base64.b64encode(block.tobytes()).decode("ascii")


def build(root, dest):
    data, evaluation = root / "data", root / "evaluation"
    with (data / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        shots = sorted(r["clip_id"] for r in csv.DictReader(file) if r["split"] == "T")
    assert len(shots) == len(set(shots)) == 200
    with (evaluation / "per_clip.csv").open(encoding="utf-8-sig", newline="") as file:
        scores = {(r["clip_id"], r["method"]): r for r in csv.DictReader(file)}
    payload = []
    for clip in shots:
        directory = data / "shots" / clip
        ref = json.loads((directory / "poses.json").read_bytes())["frames"]
        ground = np.array([r["transform_matrix"] for r in ref[:120:4]], dtype=np.float64)
        caption = json.loads((directory / "caption.json").read_bytes())["Movement"]
        series = {"truth": {"poses": align_and_pack(ground, True)}}
        for method in METHODS[1:]:
            score = scores[clip, method]
            with np.load(evaluation / "rollouts" / method / (clip + ".npz"), allow_pickle=False) as raw:
                assert str(raw["status"]) == score["status"]
                if score["status"] == "valid":
                    series[method] = {
                        "poses": align_and_pack(raw["normalized_c2w"].astype(np.float64), False),
                        "ade": float(score["position_ade"]),
                        "angle": float(score["rotation_deg"]),
                    }
                else:
                    series[method] = {"status": score["status"]}
        payload.append({"clip": clip, "caption": caption, "series": series})
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = PAGE.replace("__TRAJECTORIES__", encoded.replace("<", "\\u003c"))
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(dest)
    print(f"{len(payload)} test shots, {len(scores)} generated paths, {dest.stat().st_size:,} bytes: {dest}")


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DataDoP · 脱库生成轨迹对比</title>
<style>
:root{color-scheme:light;--bg:#f7f8f7;--paper:#fff;--text:#1a2b32;--muted:#52646a;--line:#d7dfdd;--field:#f2f6f5}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:"Segoe UI","Microsoft YaHei",sans-serif;font-size:15px;line-height:1.5}
main{max-width:1100px;margin:auto;padding:clamp(16px,4.5vw,48px)}
h1{font-size:clamp(22px,4vw,34px);margin:0 0 18px;font-weight:650;letter-spacing:-.025em}
label,button,select,input{font:inherit}
button,select{border:1px solid var(--line);border-radius:5px;background:var(--paper);color:var(--text);min-height:37px;padding:5px 11px;cursor:pointer}
button:disabled{opacity:.4;cursor:default}
.controls,.transport,.legends{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.controls select{max-width:100%}.controls strong,.transport strong{font-size:14px}
.counter,output,.metrics{font-variant-numeric:tabular-nums}
.counter,.note{color:var(--muted);font-size:13px}.spacer{flex:1 1 auto}
#caption{min-height:28px;margin:12px 0;font-size:16px;overflow-wrap:anywhere}
.scene{background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden}
canvas{display:block;width:100%;height:clamp(290px,49vw,480px);touch-action:none;cursor:grab}
canvas:active{cursor:grabbing}
.transport{padding:11px 14px;border-top:1px solid var(--line);background:var(--field)}
#frame{flex:1 1 110px;min-width:90px;accent-color:#246d62}
.transport output{font-size:14px;white-space:nowrap;min-width:66px}
.transport button{min-width:62px}
table{width:100%;border-collapse:collapse;margin:15px 0 0;font-size:14px}
td,th{text-align:right;border-bottom:1px solid var(--line);padding:7px 4px}
td:first-child,th:first-child{text-align:left}
th{font-weight:600;color:var(--muted)}td label{display:inline-flex;align-items:center;gap:7px;cursor:pointer}
td input{width:16px;height:16px;accent-color:#246d62}
.swatch{width:23px;height:0;border-top:3px solid;display:inline-block}
.note{margin:10px 0 0}.sr{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
@media(max-width:520px){main{padding:13px} .controls{gap:5px}.controls button,.controls select{padding:4px 7px}.spacer{display:none}table{font-size:12px}.swatch{width:15px}td label{gap:3px}.transport{padding:8px}}
</style></head><body><main>
<h1>脱库生成轨迹对比</h1>
<div class="controls"><label for="shot"><strong>测试镜头</strong></label>
<button id="previous" aria-label="上一个镜头">‹</button><select id="shot"></select><button id="next" aria-label="下一个镜头">›</button><span id="count" class="counter"></span>
<span class="spacer"></span><label for="view"><strong>视角</strong></label><select id="view">
<option value="oblique">斜视</option><option value="front">正视</option><option value="top">俯视</option><option value="side">侧视</option><option value="custom" hidden>自由视角</option></select>
</div>
<p id="caption" lang="en"></p>
<section class="scene" aria-label="三维轨迹与播放控制">
<canvas id="scene" role="img" aria-label="测试镜头的三维位置与朝向；可拖动旋转，滚轮缩放。">三维轨迹显示区域</canvas>
<div class="transport"><button id="play">播放</button><label for="frame">位姿</label><input id="frame" type="range" min="0" max="29" step="1" value="0"><output id="frameLabel" for="frame"></output><span class="note">拖动旋转 · 滚轮缩放</span></div>
</section>
<table class="metrics"><thead><tr><th>显示轨迹</th><th>平均位置误差</th><th>平均朝向误差</th></tr></thead><tbody id="methodRows"></tbody></table>
<p class="note">各轨迹对齐首帧，位置按评测使用的归一化单位表示。线框表示相机视野方向。误差在 30 个位姿上取平均。</p>
<span id="status" class="sr" aria-live="polite"></span>
<script type="application/json" id="records">__TRAJECTORIES__</script>
<script>
(() => {
 "use strict";
 const records=JSON.parse(document.getElementById("records").textContent);
 const ids=["truth","baseline","meta","plain","uniform"];
 const labels={truth:"DataDoP 参考轨迹",baseline:"原始 GenDoP",meta:"示范反馈适配器",plain:"普通适配器",uniform:"均匀示范适配器"};
 const colors={truth:"#117263",baseline:"#bb591c",meta:"#315bbc",plain:"#864590",uniform:"#6e7622"};
 const dashes={truth:[],baseline:[7,4],meta:[],plain:[2,3],uniform:[9,3,2,3]};
 const show={truth:true,baseline:true,meta:true,plain:false,uniform:false};
 const $=id=>document.getElementById(id);
 const canvas=$("scene"),g=canvas.getContext("2d"),shot=$("shot"),view=$("view"),play=$("play"),frame=$("frame");
 const presets={oblique:[-.7,.47],front:[0,0],top:[0,Math.PI/2],side:[Math.PI/2,0]};
 let index=0, k=0, matrices={}, pivot=[0,0,0], span=1, yaw=presetYaw(),pitch=.47,zoom=1;
 let drag=null,ticket=0,playing=false;
 function presetYaw(){return presets.oblique[0]}
 function unpack(encoded){
   const chars=atob(encoded),bytes=Uint8Array.from(chars,c=>c.charCodeAt(0));
   const v=new DataView(bytes.buffer);const a=new Float32Array(bytes.byteLength/4);
   for(let j=0;j<a.length;j++){a[j]=v.getFloat32(4*j,true)}
   return a;
 }
 function pos(a,i){return [a[i*12+3],a[i*12+7],a[i*12+11]]}
 function apply(a,i,x,y,z){
   const o=i*12;return [0,4,8].map(u=>a[o+u]*x+a[o+u+1]*y+a[o+u+2]*z+a[o+u+3]);
 }
 function clip(v,a,b){return Math.min(b,Math.max(a,v))}
 function setShot(i){
   stop();index=clip(i,0,records.length-1);k=0;frame.value=0;shot.value=String(index);
   const r=records[index];matrices={};let min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
   for(const id of ids){
     const s=r.series[id],box=$("vis-"+id);
     box.disabled=!s.poses;box.checked=!!s.poses&&show[id];
     const posText=$("ade-"+id),angleText=$("angle-"+id);
     posText.textContent=id==="truth"?"参考":s.poses?s.ade.toFixed(3):"生成无效";
     angleText.textContent=id==="truth"?"参考":s.poses?s.angle.toFixed(1)+"°":"—";
     if(!s.poses)continue;
     const a=unpack(s.poses);matrices[id]=a;
     for(let j=0;j<30;j++){const p=pos(a,j);for(let d=0;d<3;d++){min[d]=Math.min(min[d],p[d]);max[d]=Math.max(max[d],p[d]);}}
   }
   pivot=min.map((v,d)=>(v+max[d])/2);
   span=Math.max(.05,Math.hypot(...max.map((v,d)=>v-min[d])));
   zoom=1;$("count").textContent=(index+1)+" / "+records.length;
   $("previous").disabled=index===0;$("next").disabled=index===records.length-1;
   $("caption").textContent=r.caption;$("status").textContent=r.clip;draw();
 }
 function draw(){
   const W=canvas.clientWidth,H=canvas.clientHeight;
   if(!W||!H)return;
   const dpr=Math.min(window.devicePixelRatio||1,2),bw=Math.round(W*dpr),bh=Math.round(H*dpr);
   if(canvas.width!==bw||canvas.height!==bh){canvas.width=bw;canvas.height=bh}
   g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
   g.lineCap="round";g.lineJoin="round";g.font="12px Segoe UI, sans-serif";
   const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
   const scale=Math.min(W*.75,H*.77)*zoom/span;
   const project=p=>{let x=p[0]-pivot[0],y=p[1]-pivot[1],z=p[2]-pivot[2];return [W*.5+(cy*x-sy*z)*scale,H*.5-(cp*y-sp*(sy*x+cy*z))*scale]};
   const stroke=(points,color,width,dash=[],alpha=1)=>{
     g.strokeStyle=color;g.lineWidth=width;g.setLineDash(dash);g.globalAlpha=alpha;g.beginPath();
     points.forEach((p,j)=>{if(j)g.lineTo(...p);else g.moveTo(...p)});g.stroke();
     g.setLineDash([]);g.globalAlpha=1;
   };
   const line=(points,...style)=>stroke(points.map(project),...style);
   const dot=(p,r,color)=>{g.fillStyle=color;g.beginPath();g.arc(p[0],p[1],r,0,2*Math.PI);g.fill()};
   const floor=pivot[1]-span*.4, step=span/5, reach=span*.6;
   for(let i=-3;i<=3;i++){
     line([[pivot[0]+i*step,floor,pivot[2]-reach],[pivot[0]+i*step,floor,pivot[2]+reach]],"#dce4e1",1);
     line([[pivot[0]-reach,floor,pivot[2]+i*step],[pivot[0]+reach,floor,pivot[2]+i*step]],"#dce4e1",1);
   }
   for(const id of ids){
     const a=matrices[id];if(!a||!show[id])continue;
     const path=Array.from({length:30},(_,j)=>pos(a,j));line(path,colors[id],id==="truth"?2.8:2.4,dashes[id],.93);
     const p=path[k],l=span*.055;
     const corners=[[-.62,-.38],[.62,-.38],[.62,.38],[-.62,.38]].map(([x,y])=>apply(a,k,x*l,y*l,-l));
     corners.forEach(end=>line([p,end],colors[id],1.35,[],.94));line([...corners,corners[0]],colors[id],1.5);
     dot(project(p),3.2,colors[id]);
   }
   const origin=[35,H-34],axis=[[1,0,0],[0,1,0],[0,0,1]];g.textAlign="center";
   axis.forEach(([x,y,z],j)=>{
     const dx=cy*x-sy*z,dy=-(cp*y-sp*(sy*x+cy*z));
     if(Math.hypot(dx,dy)<.14)return;
     stroke([origin,[origin[0]+18*dx,origin[1]+18*dy]],"#53686e",1.15);
     g.fillStyle="#394d54";g.fillText("XYZ"[j],origin[0]+26*dx,origin[1]+26*dy+4);
   });
   $("frameLabel").textContent=(k+1)+" / 30";
 }
 function stop(){playing=false;cancelAnimationFrame(ticket);play.textContent="播放"}
 function start(){
   if(playing){stop();return}
   if(k===29)k=0;
   playing=true;play.textContent="暂停";const startFrame=k, start=performance.now();
   function step(now){
     if(!playing)return;
     k=Math.min(29,startFrame+Math.floor((now-start)/135));frame.value=String(k);draw();
     if(k>=29){stop();$("status").textContent="播放结束"}else ticket=requestAnimationFrame(step);
   }
   step(start);
 }
 records.forEach((r,i)=>shot.add(new Option(r.clip,String(i))));
 const body=$("methodRows");
 for(const id of ids){
   const row=body.insertRow(),label=document.createElement("label"),box=document.createElement("input"),swatch=document.createElement("span");
   box.type="checkbox";box.id="vis-"+id;box.addEventListener("change",()=>{show[id]=box.checked;draw()});
   swatch.className="swatch";swatch.setAttribute("aria-hidden","true");swatch.style.borderColor=colors[id];
   if(dashes[id].length)swatch.style.borderTopStyle="dashed";
   label.append(box,swatch,document.createTextNode(labels[id]));row.insertCell().appendChild(label);
   row.insertCell().id="ade-"+id;row.insertCell().id="angle-"+id;
 }
 $("previous").onclick=()=>setShot(index-1);$("next").onclick=()=>setShot(index+1);
 shot.onchange=()=>setShot(Number(shot.value));
 view.onchange=()=>{if(presets[view.value]){[yaw,pitch]=presets[view.value];zoom=1;draw()}};
 frame.oninput=()=>{stop();k=Number(frame.value);draw()};play.onclick=start;
 canvas.onpointerdown=e=>{if(!e.isPrimary||e.button!==0)return;drag=[e.clientX,e.clientY,yaw,pitch];canvas.setPointerCapture(e.pointerId)};
 canvas.onpointermove=e=>{if(!drag||!e.isPrimary)return;yaw=drag[2]-(e.clientX-drag[0])*.009;
   pitch=clip(drag[3]+(e.clientY-drag[1])*.009,-Math.PI/2,Math.PI/2);view.value="custom";draw()};
 canvas.onlostpointercapture=()=>{drag=null};
 canvas.addEventListener("wheel",e=>{e.preventDefault();zoom=clip(zoom*Math.exp(-e.deltaY*.0013),.45,3.5);draw()},{passive:false});
 new ResizeObserver(draw).observe(canvas);setShot(0);
})();
</script></main></body></html>"""


if __name__ == "__main__":
    build(ROOT, ROOT / "evaluation/轨迹对比.html")
