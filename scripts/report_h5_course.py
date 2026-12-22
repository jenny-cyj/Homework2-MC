"""Side-by-side playback of the MineRL controlled movement trials."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_aim import OUT, write_csv

DIR=OUT/'h5_course'
LABELS={'step':'台阶','canopy':'低顶障碍 · 远标记','step_high':'台阶 · 高标记','canopy_near':'低顶障碍 · 近标记'}


def build():
    scores=[]
    clips={}
    for lane,label in LABELS.items():
        pair=[]
        for version in ('H4','H5','H5.1'):
            path=DIR/(lane+'_'+version)
            d=json.loads((path/'result.json').read_text())
            assert d['lane']==lane and d['version']==version
            rows=d.pop('rows')
            for r in rows:
                assert (path/f"{r['t']}.png").is_file()
            assert (path/f"{d['elapsed']}.png").is_file()
            flags=[r['t'] for r in rows if {'climb_try','flank'} & set(r['events'])]
            scores.append(dict(**d,trigger=flags))
            rows.append(dict(t=d['elapsed'],phase='已通过' if d['passed'] else '未通过',
                             macro='结束',events=[],side=0,x=d['end'][0],y=d['end'][1],z=d['end'][2]))
            pair.append(dict(**d,rows=rows,path=path.name))
        a=pair[0]['rows'][0]
        assert all(a[k]==d['rows'][0][k] for d in pair[1:] for k in ('x','y','z','pitch','yaw','target'))
        clips[label]=pair
    write_csv('h5_course',scores)
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>H4、H5 与 H5.1 · 固定障碍测试</title>
<style>body{max-width:1550px;margin:28px auto;padding:0 12px;background:#f2f5f4;color:#16332f;font:16px/1.6 system-ui}
main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}img{width:100%;border-radius:12px}input{width:100%}
button,select{font:inherit;padding:6px 12px;border:1px solid #8fbdb2;border-radius:8px;background:white;color:#135f54}
h1{font-size:23px}h2{font-size:18px}p{color:#536863}a{color:#056c5c}@media(max-width:720px){main{grid-template-columns:1fr}}</style>
<h1>固定障碍测试 · H4、H5 与 H5.1</h1>
<p>紫色羊毛块提供视觉目标。相同位置出发，越过障碍至 z ≥ 2.4，台阶还要求高度 ≥ 65。退出追踪或 80 刻停止。只测移动，不计狩猎成功率。</p>
<select id="lane" aria-label="障碍"></select> <button id="play">播放</button> <span id="clock"></span> · <a href="h5_course.csv">下载结果</a>
<input id="at" type="range" value="0" min="0" aria-label="游戏刻">
<main><section id="H4"></section><section id="H5"></section><section id="H5.1"></section></main>
<p>三版按游戏刻同步，各显示当前或最近一次决策画面。先结束的一侧停在末帧。</p>
<script>
const data=__DATA__, el=id=>document.getElementById(id), lane=el('lane'), at=el('at')
let timer
for(const name of Object.keys(data))lane.add(new Option(name,name))
function stop(){clearInterval(timer);timer=null;el('play').textContent='播放'}
function draw(){
 const t=Number(at.value)
 el('clock').textContent=t+' / '+at.max+' 刻'
 for(const d of data[lane.value]){
  const r=d.rows.filter(f=>f.t<=t).pop()
  const side=r.side<0?'左绕':r.side>0?'右绕':r.events.includes('climb_try')?'尝试上坡':''
  const title=d.version+' · '+d.elapsed+' 刻 · '+(d.passed?'通过':'未通过')
  el(d.version).innerHTML='<h2>'+title+'</h2><img alt="'+title+'" src="h5_course/'+d.path+'/'+r.t+'.png"><div>'+r.t+' 刻 · '+r.phase+' / '+r.macro+' '+side+'</div><small>位置　'+[r.x,r.y,r.z].map(a=>a.toFixed(2)).join('，')+'</small>'
 }
 if(t>=Number(at.max))stop()
}
function selectLane(){
 const name=Object.keys(data).find(k=>data[k][0].lane===location.hash.slice(1))
 lane.value=name||Object.keys(data)[0]
 stop();at.max=Math.max(...data[lane.value].map(d=>d.elapsed));at.value=0;draw()
}
lane.onchange=()=>{location.hash=data[lane.value][0].lane}
window.onhashchange=selectLane
at.oninput=()=>{stop();draw()}
el('play').onclick=()=>{if(timer)return stop();if(at.value===at.max)at.value=0;el('play').textContent='暂停';timer=setInterval(()=>{at.stepUp();draw()},115)}
selectLane()
</script></html>"""
    (OUT/'h5_course.html').write_text(page.replace('__DATA__',json.dumps(clips,ensure_ascii=False)))


if __name__=='__main__':
    build()
