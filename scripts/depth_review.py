"""Render the offline comparison from measured CSVs and saved float depth arrays."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.depth_infer import BASE, MODELS, read, digest


def heat(z):
    # Fixed scale for both models, piecewise linear from 0 to 16 blocks.
    colors = [(255,229,129),(241,140,63),(196,77,83),(91,85,159),(37,96,148),(15,34,52)]
    channels = [np.interp(z,[0,1.5,3,5,8,16],channel) for channel in zip(*colors)]
    rgb = np.stack(channels,axis=2).astype(np.uint8)
    rgb[z<=0] = 0
    return Image.fromarray(rgb)


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>路线四 B 组 · 深度估计回放</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1320px;padding:22px;background:#f6f6f1;
font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#1e3632}h1,h2,p{margin:6px 0}
h1{font-size:clamp(24px,3vw,35px)}h2{font-size:18px}a{color:#126258}header{margin-bottom:18px}
nav,section,.tools,.key{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
section{border-block:1px solid #becfc6;padding:14px 0;margin:12px 0}select,button{font:inherit;
cursor:pointer;color:inherit;border:1px solid #a9beb6;background:white;padding:5px 9px;border-radius:6px;
max-width:100%}button:hover,button[aria-current=true]{background:#174e46;color:white}
table{width:100%;border-collapse:collapse;min-width:620px;background:white}td,th{padding:6px 12px;
text-align:right;border-bottom:1px solid #d8e0dd}th:first-child,td:first-child{text-align:left}
th{background:#e3ece6}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
figure{margin:0;padding:8px;background:white;border:1px solid #d8e0dd;border-radius:6px}
img{display:block;width:100%;aspect-ratio:1}small,figcaption{color:#465f5a}b{color:#9b4018}
.crop{position:relative;display:block}.crop:after{content:"";position:absolute;inset:33.59375%;
outline:2px solid #ffe581;box-shadow:0 0 0 1000px #081a2270;pointer-events:none}figure a{overflow:hidden}
.key i{height:12px;width:220px;background:linear-gradient(90deg,#ffe581,#f18c3f 9%,#c44d53 19%,
#5b559f 31%,#256094 50%,#0f2234)}.tools{margin:10px 0}
@media(max-width:760px){.grid{grid-template-columns:1fr}body{padding:12px}h2{font-size:17px}}
</style>
<header><small>路线四　/　B 组　/　离线回放</small><h1>深度估计能提前发现断坡吗？</h1>
<p>只比较同一方向的第一步判断。一次快速下降只算一次，提前预警须早于下降窗口。低头复看单列。</p>
<div style="overflow:auto"><table><thead><tr><th>方案</th><th>提前报断坡</th><th>提前报任一险情¹</th>
<th>含低头复看</th><th>高处误报</th><th>台阶与坡地误报</th><th>低头误报</th></tr></thead><tbody id="summary"></tbody></table></div>
<small>¹ 含水面、岩浆和断坡。表中模型使用匹配视野的中心裁剪。右三列只计断坡提示。9 段快速下降不能代表自然发生率。</small></header>
<section><select id="filter" aria-label="样本组"></select><button id="prev">← 上一张</button>
<select id="sample" aria-label="具体画面"></select><button id="next">下一张 →</button><span id="count"></span></section>
<h2 id="title"></h2><div id="event"></div><nav id="ticks"></nav>
<div class="tools"><button id="switch">切换视野</button><b id="mode"></b>
<div class="key">近 0 格<i></i>远 16 格以上</div><small>黑色表示无效值。点击图片看原尺寸。</small></div>
<main class="grid">
<figure><h2>原图 · V2</h2><a target="_blank"><img alt="游戏原图"></a><figcaption></figcaption></figure>
<figure><h2>V3-A · Depth4MC</h2><a target="_blank"><img alt="Depth4MC 深度图"></a><figcaption></figcaption></figure>
<figure><h2>V3-B · Depth Anything V2 MC</h2><a target="_blank"><img alt="DA V2 MC 深度图"></a><figcaption></figcaption></figure>
</main><p id="note"></p>
<small>落差取前方通道内估计高差的第 75 百分位，达到 3 格报警。正前方躯干高度的中位距离不足 1.5 格时单独提示障碍。
距离是模型估计值，实际落差没有逐像素真值。</small>
<section><a href="projections.csv">视野和阈值对照</a><a href="projected_frames.csv">逐帧</a><a href="projected_metrics.csv">分类统计</a>
<a href="crop_events.csv">提前预警</a><a href="crop_maps.csv">逐地图</a><a href="camera.csv">视野估计</a>
<a href="latency.csv">全图耗时</a><a id="tilt-link" href="tilt_controls/controls.csv">低头对照</a></section>
<script>
const {frames,events,summary,tilt,projections}=DATA_HERE;
const el=id=>document.getElementById(id), figs=document.querySelectorAll("figure");
const arms=["v2","depth4mc","da2mc"], names=["V2 规则","V3-A 加 Depth4MC","V3-B 加 DA V2 MC"];
const groups=[
 ["快速下降参考帧",r=>r.sample==="fall"],["仅提前观察帧",r=>r.early==="1"],
 ["全部下降窗口",r=>r.event],["高处稳定前进",r=>r.sample==="high"],
 ["安全台阶或缓坡",r=>r.safe_slope==="1"],["普通可走",r=>r.sample==="interval"&&r.ordinary==="1"],
 ["确认受阻",r=>r.sample==="interval"&&r.obstacle==="1"],["固定抽样",r=>r.sample==="interval"],
 ["裁剪后两模型判断不同",r=>(Number(r.depth4mc_crop)>=3)!==(Number(r.da2mc_crop)>=3)],["补测低头对照",r=>r.sample==="tilt"],
 ["全部截图",r=>true]];
if(!tilt.length)el("tilt-link").hidden=true;
frames.push(...tilt);
const why={height:"高处复看",edge:"疑似边缘复看",texture:"纹理复看",water:"避水转向",lava:"避岩浆转向",
 drop:"断坡转向",landing:"复查落脚点",ground_level:"恢复平视",pass:"放行"};
const fmt=v=>!v?"不可见或无效":Number(v).toFixed(2)+" 格";
const labels={forward:"步行",forward_jump:"跳跃前进",sprint_jump:"冲刺跳"};
for (const [i,m] of arms.entries()){
 const result=projections.find(r=>r.model===m&&r.projection==="crop"&&Number(r.threshold)===3);
 const stat=(k,x,field)=>i?result[field]:summary.find(r=>r.model===m&&r.signal===k)[x];
 const tr=el("summary").insertRow();
 for(const val of [names[i],stat("drop","early","early")+"/"+events.length,stat("alert","early","with_water")+"/"+events.length,
 stat("pause","early","with_probe")+"/"+events.length,stat("drop","high","high")+"/"+frames.filter(groups[3][1]).length,
 stat("drop","slope","slope")+"/"+frames.filter(groups[4][1]).length,(i?result.tilt:0)+"/"+tilt.length])tr.insertCell().textContent=val;
}
for(const [i,[label,test]] of groups.entries()){
 const n=frames.filter(test).length;
 if(n)el("filter").add(new Option(label+" · "+n,i));
}
let subset=[],useCrop=true;
function selectGroup(i,name){
 el("filter").value=i;
 subset=frames.filter(groups[i][1]);
 if(i===2)subset.sort((a,b)=>a.event.localeCompare(b.event)||a.tick-b.tick);
 el("sample").replaceChildren();
 for(const r of subset)el("sample").add(new Option(r.file,r.file));
 if(name)el("sample").value=name;
 show();
}
function show(){
 const i=el("sample").selectedIndex,r=subset[i],e=events.find(e=>e.file===r.event);
 el("count").textContent=(i+1)+" / "+subset.length;
 el("title").textContent=r.file+"　"+(r.evidence||(e&&e.note)||"");
 el("event").textContent=e?"下降窗口始于第 "+e.start+" 刻，掉血 "+e.loss+"。带星号的帧计入提前预警。":
 (r.sample==="tilt"?"补测低头对照，16 刻内前移 "+r.move16+" 格，24 刻后高度变化 "+r.dy24+" 格。":"");
 el("ticks").replaceChildren();
 if(e)for(const f of frames.filter(a=>a.event===r.event).sort((a,b)=>a.tick-b.tick)){
  const b=document.createElement("button");
  b.textContent=f.tick+(f.early==="1"?" *":"");
  b.setAttribute("aria-current",f.file===r.file);
  b.onclick=()=>selectGroup(2,f.file);el("ticks").append(b);
 }
 const cropped=useCrop&&!!r.depth4mc_crop;
 el("switch").disabled=!r.depth4mc_crop;
 el("switch").textContent=cropped?"查看原视野":"查看裁剪";
 el("mode").textContent=cropped?"约 70° · 模型只看黄框内":"约 130° · 模型看全图"+(r.depth4mc_crop?"":" · 此帧未补跑裁剪");
 for(const [j,m] of arms.entries()){
  const rgb=r.sample==="tilt"?"tilt_controls/rgb/":"../../terrain_b18/rgb/";
  const fig=figs[j],src=(j===0?rgb:(cropped?"heat/crop/":"heat/")+m+"/")+r.file;
  fig.querySelector("a").className=j===0&&cropped?"crop":"";
  fig.querySelector("a").href=src;fig.querySelector("img").src=src;
  const field=m+(cropped?"_crop":"_wide"),drop=r[field],dist=r[field+"_distance"];
  const desc=j===0?(r.reason?labels[r.proposal]+" · "+why[r.reason]:"仅展示，不计入狩猎比较"):
   (r.reason?"估计落差 "+fmt(drop)+"　"+(Number(drop)>=3?"报断坡":"未报断坡")+
   (dist?"　前方 "+fmt(dist)+(Number(dist)<1.5?" · 近障碍":""):""):"仅展示深度图");
  fig.querySelector("figcaption").textContent=desc;
 }
 el("note").textContent="俯仰 "+Number(r.pitch).toFixed(1)+"°　高度 "+Number(r.y).toFixed(1)+
 "　原动作 "+r.action+(r.v2_warning?"　V2 落脚点取样为空":"")+
 (r.proposal&&r.proposal!==r.action?"　用前跳试探当前方向":"");
}
el("filter").onchange=()=>selectGroup(Number(el("filter").value));el("sample").onchange=show;
el("switch").onclick=()=>{useCrop=!useCrop;show()};
function move(step){el("sample").selectedIndex=(el("sample").selectedIndex+step+subset.length)%subset.length;show()}
el("prev").onclick=()=>move(-1);el("next").onclick=()=>move(1);
const wanted=frames.find(r=>r.file===location.hash.slice(1));
if(wanted)selectGroup(groups.length-1,wanted.file);
else selectGroup(0,events.some(e=>e.file==="hunt_guard_8205_4168.png")?"hunt_guard_8205_4168.png":null);
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error('Invalid run name')
    root = BASE/args.run
    data = {name:read(root/(name+'.csv')) for name in ('frames','events','summary','projections')}
    extra = root/'tilt_controls/scores.csv'
    data['tilt'] = [dict(r,sample='tilt') for r in read(extra)] if extra.exists() else []
    calibrated = {r['file']:r for r in read(root/'projected_frames.csv')}
    for row in data['frames']+data['tilt']:
        row.update(calibrated.get(row['file'],{}))
    for model in MODELS:
        folder = root/'heat'/model
        folder.mkdir(parents=True,exist_ok=True)
        hashes = {r['file']:r['sha256'] for r in read(root/model/'timing.csv')}
        for row in data['frames']:
            name = row['file']
            file = root/model/(Path(name).stem+'.npy')
            if digest(file)!=hashes[name]:
                raise ValueError('Missing or changed prediction: '+name)
            if not (folder/name).exists() or (folder/name).stat().st_mtime<file.stat().st_mtime:
                heat(np.load(file,allow_pickle=False)).save(folder/name,compress_level=2)
        for row in data['tilt']:
            name = row['file']
            z = np.load(extra.parent/(model+'_'+Path(name).stem+'.npy'),allow_pickle=False)
            heat(z).save(folder/name,compress_level=2)
        output = root/'heat/crop'/model
        output.mkdir(parents=True,exist_ok=True)
        for base in (root,root/'fixed'):
            source = base/'crop'/model
            for r in read(source/'results.csv'):
                path = source/Path(r['file']).with_suffix('.npy')
                heat(np.load(path,allow_pickle=False)).save(output/r['file'],compress_level=2)
    page = PAGE.replace('DATA_HERE',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
    (root/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    main()
