"""Generate browser replays from the public, sparsely sampled RGB frames."""
import json
from pathlib import Path
import sys
import time
from scripts.report_unified_day import NAMES, STAGES

REASONS = {
    'materials':'准备材料或工具', 'search':'寻找资源', 'committed':'继续当前技能',
    'confirmed':'两次确认目标', 'inventory':'利用已有材料照明', 'eat':'进食',
    'health':'生命偏低', 'damage':'近期受伤', 'hunger':'饥饿', 'stocked':'补给已足',
    'deadline':'到达撤退时间', 'no_window':'时间不够开新任务', 'safety':'安全撤退',
    'no_safe_path':'找不到安全路线', 'no_dry_route':'找不到干燥路线',
    'dark_descent':'进入黑暗低地',
}


def schedule_text(nav):
    if 'return_at' not in nav:
        return ''
    reason = nav.get('schedule')
    label = REASONS.get(reason, reason or '安全接管')
    return f"{label} · 当前撤退线 {nav['return_at']} 刻"


STYLE = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<style>body{max-width:680px;margin:2em auto;padding:0 1em;background:#101d25;color:#eef6f9;font:16px/1.6 sans-serif}
a{color:#7ddac6}img{display:block;width:min(100%,512px);margin:12px auto;border-radius:8px}button,select{padding:6px;margin:2px;background:#254354;color:white;border:0;border-radius:5px;cursor:pointer}input{width:100%;accent-color:#60dfb4}small{color:#adbec9}</style>"""
PLAYER = """
<img id="pic" width="512" alt="Minecraft 游戏画面">
<div id="info"></div><input type="range" id="slider" min="0" value="0">
<button id="play">播放</button><button id="prev">上一帧</button><button id="next">下一帧</button>
<select id="speed"><option>1</option><option>2</option><option selected>4</option><option>8</option></select> 帧/秒
<select id="jump"><option value="">跳转阶段</option></select>
<p><small>按截图顺序播放，帧间隔不固定。空格播放或暂停，左右键逐帧。动作显示截图当刻的指令。</small></p>
<script>
const rows=DATA,el=id=>document.getElementById(id),s=el('slider'),j=el('jump');
let n=0,timer;
s.max=rows.length-1;
rows.forEach(([t,stage],i)=>{if(!i||stage!==rows[i-1][1])j.add(new Option(t+' 刻 · '+stage,i))});
function show(i){
 n=Math.max(0,Math.min(rows.length-1,i));s.value=n;
 const [t,stage,phase,act,hp,food,logs,meat,risk,schedule]=rows[n];
 el('pic').src=t+'.jpg';
 el('info').innerText='第 '+t+' 刻 · '+stage+' / '+phase+' · '+act+(risk?' · '+risk:'')+'\\n生命 '+hp+'　饥饿 '+food+'　原木 '+logs+'　肉 '+meat+'　帧 '+(n+1)+' / '+rows.length;
 if(schedule) el('info').innerText+='\\n'+schedule;
}
function stop(){clearInterval(timer);timer=null;el('play').textContent='播放'}
function toggle(){if(timer)return stop();if(n===rows.length-1)show(0);
 el('play').textContent='暂停';timer=setInterval(()=>{show(n+1);if(n===rows.length-1)stop()},1000/+el('speed').value)}
el('play').onclick=toggle;el('speed').onchange=()=>{if(timer){stop();toggle()}};
function seek(i){stop();show(i)}
el('prev').onclick=()=>seek(n-1);el('next').onclick=()=>seek(n+1);
s.oninput=()=>seek(+s.value);j.onchange=()=>{if(j.value!=='')seek(+j.value);j.value=''};
document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;
if(['ArrowLeft','ArrowRight',' '].includes(e.key)){e.preventDefault();if(e.key===' ')toggle();else seek(n+(e.key==='ArrowLeft'?-1:1))}};
show(Math.max(0,rows.findIndex(r=>r[0]>=Number(location.hash.slice(1)))));
</script></html>"""


def publish(path,html):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(html)
    tmp.replace(path)


def generate(root,cache):
    links=[]
    for log in sorted(root.glob('[ABCU]_*/try*/decisions.jsonl'),key=lambda f:f.parts[-3][2:]+f.parts[-3][0]):
        d=log.parent
        key=d.parent.name
        result=d/'result.json'
        title=NAMES[key[0]]+' · '+key[2:]+' · '+d.name
        stamp=(log.stat().st_size,result.exists())
        if cache.get(log)!=stamp:
            rows=[]
            for line in log.read_text().splitlines():
                if '"frame": true' not in line:
                    continue
                r=json.loads(line)
                rows.append([r['t'],STAGES.get(r['stage'],r['stage']),r['phase'],r['macro'],
                             r['life'],r['food'],r['log'],r['meat'],r['nav'].get('risk'),
                             schedule_text(r['nav'])])
            if not rows:
                continue
            if result.exists():
                r=json.loads(result.read_text())
                if (d/f"{r['ticks']}.jpg").exists():
                    end='生存全天' if r['completed'] else '死亡' if not r['alive'] or r['life']<=0 else '结束'
                    rows.append([r['ticks'],end,'结束','—',r['life'],r['food'],'—','—',None])
            header=f'<title>{title}</title><a href="../../index.html">全部回放</a><br>{title}'
            publish(d/'replay.html',STYLE+header+PLAYER.replace('DATA',json.dumps(rows,ensure_ascii=False)))
            cache[log]=stamp
        links.append(f'<p><a href="{d.relative_to(root)}/replay.html">{title}</a> · '+('已结束' if result.exists() else '已采集片段')+'</p>')
    publish(root/'index.html',STYLE+'<title>全天生存回放</title><h2>自然地图全天生存回放</h2>刷新页面查看新片段。'+''.join(links)+'</html>')


if __name__=='__main__':
    root=Path(sys.argv[1])
    cache={}
    while True:
        generate(root,cache)
        if '--watch' not in sys.argv or (root/'batch.exit').exists():
            break
        if time.time()-(root/'running.json').stat().st_mtime>600:
            break
        time.sleep(30)
