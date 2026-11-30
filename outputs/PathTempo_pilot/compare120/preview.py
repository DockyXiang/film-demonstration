"""Build the offline trajectory viewer and inline animation from the saved predictions."""
import json
import os
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
demo = json.loads((OUT/"cross_example.json").read_text(encoding="utf-8"))
keys = ["A_predicted","B_predicted","A_path_B_tempo"]
names = ["A 的预测","B 的预测","A 路径 + B 节奏"]
colors = ["#2857A0","#AD5931","#08796C"]


def record(key):
    m=np.asarray(demo[key])
    p=m[:,:3,3]
    r=Rotation.from_matrix(m[:,:3,:3])
    dist=np.linalg.norm(np.diff(p,axis=0),axis=1)+(r[:-1].inv()*r[1:]).magnitude()
    u=np.r_[0,dist.cumsum()]; u/=u[-1]
    return {"p":p.round(7).tolist(),"u":u.round(7).tolist(),
            "f":(-m[:,:3,2]).round(7).tolist()}


data={key:record(key) for key in keys+["A_real","B_real"]}
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Path–Tempo · 预测轨迹交换</title>
<style>*{box-sizing:border-box}body{margin:0 auto;max-width:1170px;padding:26px 20px;background:#f6f7f6;color:#20323c;font:16px "Microsoft YaHei",sans-serif}h1{font-size:25px;margin:0 0 9px}p{margin:5px 0 15px;color:#41545b}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}article{background:white;border:1px solid #cfdad9;border-radius:10px;padding:14px}h2{font-size:17px;margin:0}small{display:block;margin:6px 0;color:#4b5c63}canvas{width:100%;height:260px;display:block;touch-action:none;cursor:grab}button{background:#20594e;color:white;border:0;border-radius:6px;padding:8px 14px;font:inherit;cursor:pointer}button.secondary{background:#e2e9e7;color:#273f3b}.controls{display:flex;flex-wrap:wrap;align-items:center;gap:14px;margin:15px 0}input[type=range]{flex:1;min-width:120px}output,.val{font-variant-numeric:tabular-nums}.val{font-size:14px}#curve{width:100%;height:170px;cursor:default}.note{font-size:13px;line-height:1.6}label{cursor:pointer}@media(max-width:700px){.grid{grid-template-columns:1fr}canvas{height:200px}body{padding:12px}}</style>
<h1>交换预测的路径与节奏</h1><p>三个镜头同步播放。拖动任一轨迹可一起旋转视角。</p>
<div class="grid"><article><h2>A 的预测</h2><small>原描述要求向后移动，随后静止</small><canvas></canvas><div class="val"></div></article>
<article><h2>B 的预测</h2><small>原描述要求前半程静止，后半程向前</small><canvas></canvas><div class="val"></div></article>
<article><h2>A 路径 + B 节奏</h2><small>来自两个镜头的模型输出</small><canvas></canvas><div class="val"></div></article></div>
<div class="controls"><button id="play">播放</button><input type="range" id="time" min="0" max="60" value="30" aria-label="镜头时间"><output id="stamp"></output><button class="secondary" id="reset">重置视角</button>
<label><input id="truth" type="checkbox">叠加 A、B 的真实轨迹</label></div>
<article><h2>从输出位姿测得的运动进度</h2><canvas id="curve"></canvas></article>
<p class="note">淡线表示完整预测路径，深线表示已经走过的部分，圆点表示当前相机位置。虚线表示对应的真实轨迹。三幅图使用相同的坐标与比例。进度同时计入平移与旋转，百分比按整条轨迹归一。交换结果没有真实拍摄对照。</p>
<script>const data=__DATA__, keys=['A_predicted','B_predicted','A_path_B_tempo'], colors=['#2857a0','#ad5931','#08796c'], names=['A','B','交换'];
const panels=[...document.querySelectorAll('.grid canvas')],vals=[...document.querySelectorAll('.val')], all=Object.values(data).flatMap(i=>i.p);
const min=[0,1,2].map(j=>Math.min(...all.map(p=>p[j]))), max=[0,1,2].map(j=>Math.max(...all.map(p=>p[j]))),center=min.map((n,i)=>(n+max[i])/2),scale=Math.max(...all.map(p=>Math.hypot(...p.map((n,i)=>n-center[i]))));
let yaw=.65,pitch=.31,run=null,drag=null;const time=document.querySelector('#time'),truth=document.querySelector('#truth'),play=document.querySelector('#play');
function ctx(c){let r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;c.width=Math.round(r.width*d);c.height=Math.round(r.height*d);let g=c.getContext('2d');g.scale(d,d);g.lineCap='round';g.lineJoin='round';return [g,r.width,r.height]}
function draw(){let i=Number(time.value);document.querySelector('#stamp').textContent='时间 '+Math.round(i/60*100)+'%';
panels.forEach((c,k)=>{let [g,w,h]=ctx(c),v=data[keys[k]],s=.43*Math.min(w,h)/scale;
function pt(p){let [x,y,z]=p.map((a,i)=>a-center[i]),a=Math.cos(yaw)*x+Math.sin(yaw)*z,b=-Math.sin(yaw)*x+Math.cos(yaw)*z;return [w/2+s*a,h/2-s*(Math.cos(pitch)*y+Math.sin(pitch)*b)]}
function line(pts,color,thick,dash=[]){g.beginPath();pts.forEach((p,j)=>{let z=pt(p);if(j)g.lineTo(...z);else g.moveTo(...z)});g.strokeStyle=color;g.lineWidth=thick;g.setLineDash(dash);g.stroke();g.setLineDash([])}
if(truth.checked&&k<2)line(data[k===0?'A_real':'B_real'].p,'#667472',1.4,[4,4]);
line(v.p,colors[k]+'50',2);line(v.p.slice(0,i+1),colors[k],3);
let loc=pt(v.p[i]);g.beginPath();g.arc(...loc,4.5,0,7);g.fillStyle=colors[k];g.fill();let o=pt([0,0,0]);g.strokeRect(o[0]-3,o[1]-3,6,6);
vals[k].textContent='运动进度 '+(v.u[i]*100).toFixed(1)+'%';});
let [g,w,h]=ctx(document.querySelector('#curve')),left=40,bottom=h-24,top=18,right=w-22;
for(let f of [0,.5,1]){let y=bottom-(bottom-top)*f;g.strokeStyle='#dee5e3';g.beginPath();g.moveTo(left,y);g.lineTo(right,y);g.stroke();g.fillStyle='#54676c';g.fillText((f*100)+'%',3,y+4)}
keys.forEach((k,j)=>{let u=data[k].u;g.strokeStyle=colors[j];g.lineWidth=2;g.setLineDash(j===1?[6,4]:[]);g.beginPath();u.forEach((v,n)=>{let x=left+(right-left)*n/60,y=bottom-(bottom-top)*v;if(n)g.lineTo(x,y);else g.moveTo(x,y)});g.stroke();g.setLineDash([]);g.fillStyle=colors[j];g.fillText(names[j],left+15+46*j,top-5)});
let x=left+(right-left)*i/60;g.strokeStyle='#58696e';g.beginPath();g.moveTo(x,top);g.lineTo(x,bottom);g.stroke();g.fillStyle='#54676c';g.fillText('0%',left,bottom+16);g.fillText('镜头时间',w/2-24,bottom+16);g.fillText('100%',right-24,bottom+16)}
function stop(){clearInterval(run);run=null;play.textContent='播放'}
play.onclick=()=>{if(run){stop();return}if(+time.value===60)time.value=0;play.textContent='暂停';run=setInterval(()=>{time.value=+time.value+1;draw();if(+time.value>=60)stop()},80)};
time.oninput=()=>{stop();draw()};truth.onchange=draw;document.querySelector('#reset').onclick=()=>{yaw=.65;pitch=.31;draw()};
panels.forEach(c=>{c.onpointerdown=e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.012;pitch=Math.max(-1.45,Math.min(1.45,pitch+(e.clientY-drag[1])*.012));drag=[e.clientX,e.clientY];draw()};c.onpointerup=c.onpointercancel=()=>drag=null});window.onresize=draw;draw();</script></html>'''
(OUT/"viewer.html").write_text(page.replace("__DATA__",json.dumps(data,separators=(",",":"))),encoding="utf-8")

font_path = os.environ.get("PATH_TEMPO_FONT") or font_manager.findfont(
    font_manager.FontProperties(family=["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]))
font=lambda size: ImageFont.truetype(font_path,size)
title,text,small=font(23),font(17),font(14)
projection=np.array([[.78,.12,.61],[-.20,-.91,.36]])
coords=[np.array(data[k]["p"])@projection.T for k in keys]
allpos=np.vstack(coords); mid=(allpos.max(0)+allpos.min(0))/2
scale=min(235/max(np.ptp(allpos[:,0]),1e-4),130/max(np.ptp(allpos[:,1]),1e-4))
frames=[]
for i in range(0,61,2):
    im=Image.new("RGB",(930,296),"#f6f7f6");d=ImageDraw.Draw(im)
    d.text((16,9),"两条模型预测与一次路径、节奏交换",font=title,fill="#20323c")
    d.text((746,17),f"镜头时间   {i/60:4.0%}",font=text,fill="#41545b")
    for j,(name,key,color,xy) in enumerate(zip(names,keys,colors,coords)):
        left=10+j*306
        d.rounded_rectangle([left,53,left+298,255],radius=8,fill="white",outline="#d5dddb")
        d.text((left+12,62),name,font=text,fill=color)
        pp=(xy-mid)*scale+np.array([left+149,156]); pts=[tuple(map(float,p)) for p in pp]
        pale=tuple(round(.25*int(color[v:v+2],16)+.75*255) for v in (1,3,5))
        d.line(pts,fill=pale,width=3)
        if i: d.line(pts[:i+1],fill=color,width=4)
        sx,sy=pts[0];d.rectangle((sx-3,sy-3,sx+3,sy+3),outline="#303d43")
        x,y=pts[i];d.ellipse((x-5,y-5,x+5,y+5),fill=color,outline="white",width=1)
        d.text((left+13,223),f"运动进度  {data[key]['u'][i]:.1%}",fill="#37474d",font=text)
    d.text((16,267),"三幅图坐标与比例一致。方框为起点，圆点为相机位置，淡线为完整预测路线。",font=small,fill="#52626a")
    frames.append(im)
frames[15].save(OUT/"midpoint.png")
frames[0].save(OUT/"cross_preview.gif",save_all=True,append_images=frames[1:],
               duration=[140]*15+[950]+[140]*14+[650],loop=0,optimize=True)
