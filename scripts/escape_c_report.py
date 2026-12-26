"""Static terrain comparison. Build within the shared private runs directory."""
import argparse
import csv
import json
from pathlib import Path


def build(root):
    records={}
    stats=[]
    for name in ('terrain01','terrain02'):
        for a in csv.DictReader((root/name/'summary.csv').open()):
            key=name+'/'+a['lane']
            d=root/name/a['arm']
            log=json.loads((d/(a['lane']+'.json')).read_text())
            records.setdefault(key,[]).append(dict(arm=a['arm'],summary=a,
                frames=[dict(t=v['t'],image=f"{name}/{a['arm']}/{a['lane']}_sensor_{v['t']}.png",
                             risk=v['safety'].get('risk'),level=v['safety'].get('level'),cmd=v['action'],
                             depth=v['safety'].get('depth',{}).get('verdict'),hp=v['life'],air=v['air'])
                        for v in log['decisions']]))
    for p in root.glob('c_natural*/*/comparison.json'):
        name=str(p.parent.relative_to(root))
        for a in json.loads(p.read_text()):
            path=name+'/'+a['arm']
            trace=json.loads((root/path/'trace.json').read_text())
            rows=trace['rows']
            if a['arm']=='u2':
                base=rows
            a['first_change']=next((r['t'] for b,r in zip(base,rows)
                if any(r[k]!=b[k] for k in ('camera','keys'))),None)
            a['damage']=[r['t'] for i,r in enumerate(rows) if i and r['life']<rows[i-1]['life']]
            a['passes']=[r['t'] for r in rows if r['nav'].get('decision') and
                         r['nav'].get('depth',{}).get('verdict')=='pass']
            stats.append(dict(scene=name,**a))
            a['review']=not a['same_start'] or a['first_mae']>5
            a['first_move']=next((v['t']for v in rows if (v['x']-rows[0]['x'])**2+(v['z']-rows[0]['z'])**2>.0625),None)
            a['report']=path+'/index.html'
            records.setdefault(name,[]).append(dict(arm=a['arm'],summary=a,frames=[
               dict(t=v['t'],image=f"{path}/{v['t']}.png",risk=v['nav'].get('risk'),
                    cmd=' '.join(v['keys']),level=v['nav'].get('level'),depth=v['nav'].get('depth',{}).get('verdict'),
                    hp=v['life'],air=v['air'])for v in rows if v['t']%2==0]))
    if stats:
        with (root/'terrain.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=sorted(set(k for r in stats for k in r)))
            w.writeheader()
            w.writerows(stats)
    for group in records.values():
        for item in group:
            for row in item['frames']:
                assert (root/row['image']).is_file()
    (root/'terrain.html').write_text("""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>危险地形对照</title>
<style>body{margin:3vw auto;width:92vw;max-width:1220px;background:#131d23;color:#ecf1f3;font:16px/1.6 system-ui}
div{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}img{width:100%}select,button{font:inherit;border-radius:6px;padding:6px 14px}
article{background:#1d3039;padding:14px;border-radius:10px}input{width:55%;accent-color:#87debc}a,b{color:#a6ebca}small{color:#ffcb80}
@media(max-width:680px){div{grid-template-columns:1fr}input{width:90%}}</style>
<h1>危险地形 · 三臂对照</h1>
<p>受控回归 12/12 通过。首轮 DA476 水池首帧异常，已保留并重跑。自然图需按轨迹独立判读。受控画面按最近一次决策对齐。</p>
<select id="sc"></select> <button id="play">播放</button> <input type="range" value="0" min="0" id="slider"> <span id="at"></span>
<p id="events"></p><a href="terrain.csv">自然图指标与掉血刻</a> · <a href="escape/index.html">脱困专项</a>
<div id="grid"></div>
<script>const data="""+json.dumps(records,ensure_ascii=False)+""", keys=Object.keys(data), get=id=>document.getElementById(id), sel=get("sc"), slider=get("slider");
for(const k of keys)sel.add(new Option(k,k));
let timer;function stop(){clearInterval(timer);timer=null;get("play").textContent="播放"}
function show(){let t=+slider.value;history.replaceState(null,"","#"+new URLSearchParams({scene:sel.value,t}));get("at").textContent="第 "+t+" 刻";
data[sel.value].forEach((v,i)=>{let x=v.frames.filter(f=>f.t<=t).at(-1),el=get('grid').children[i];
el.querySelector("img").src=x.image;el.querySelector("p").textContent="t "+x.t+"　"+(x.risk||"无警报")+"　"+(x.level||"")+"　"+(x.depth||"")+"　"+(x.cmd||"等待")+"　生命 "+x.hp+"　氧气 "+x.air})}
function load(){stop();let actions=get("events");actions.replaceChildren();
for(let t of [...new Set(data[sel.value].flatMap(v=>v.summary.damage||[]))]){
  for(let k of [t-18,t]){let b=document.createElement("button");b.textContent=(k===t?"掉血 ":"回看 ")+k;b.onclick=()=>{stop();slider.value=k;show()};actions.append(b)}
}
slider.max=Math.max(...data[sel.value].map(v=>+v.summary.ticks));slider.value=0;get("grid").replaceChildren(...data[sel.value].map(v=>{let el=document.createElement("article"),s=v.summary;
el.innerHTML="<b>"+v.arm+"</b>　"+s.ticks+" 刻　<small>"+(String(s.review).toLowerCase()==="true"?"配对待核":"起点已核")+"</small><img alt='游戏画面'><p></p>分割 "+s.segmented+" 次 · 深度 "+s.depth_calls+" 次"+(s.report?"<br><a href='"+s.report+"'>打开轨迹回放</a>":"");return el}));show()}
get("play").onclick=()=>{if(timer){stop();return}if(+slider.value>=+slider.max)slider.value=0;get("play").textContent="暂停";timer=setInterval(()=>{slider.value=+slider.value+1;show();if(+slider.value>=+slider.max)stop()},50)};
let q=new URLSearchParams(location.hash.slice(1));
sel.value=keys.includes(q.get('scene'))?q.get('scene'):(keys.includes("c_natural01/drop")?"c_natural01/drop":"terrain02/lava");
slider.oninput=show;sel.onchange=load;load();slider.value=+(q.get("t")||0);show()</script>""")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    build(p.parse_args().root)
