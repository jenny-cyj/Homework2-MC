"""Offline preview of real 512px pre-action observations and teacher labels."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc_rl.render import encode_frame
from mc_rl.macros import MACROS

PAGE = '''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>高清示范</title>
<style>
body{background:#101c22;color:#f3f6f3;font:16px/1.5 system-ui;margin:2em auto;width:min(92%,620px)}
img{display:block;width:100%;border-radius:10px}button,input{accent-color:#78d5a9}
button{padding:.5em 1em;border:none;border-radius:6px;background:#78d5a9;color:#10201d}
div{display:flex;gap:1em;align-items:center;margin:.6em 0}input{flex:1}b{color:#78d5a9}
small{color:#aec2c7}strong{margin-left:auto}
</style><small>512 × 512　老师示范　·　动作执行前的画面</small>
<h2 id="title"></h2><img id="pic" alt="第一人称观测"><div><span id="step"></span>
<strong id="time"></strong><b id="action"></b></div>
<div><button id="btn">播放</button><input id="slider" type="range" min="0" value="0"></div>
<small>左右键逐帧，空格暂停或播放。预览使用 JPEG，训练使用原始 RGB。</small>
<script>
const data=DATA, byId=id=>document.getElementById(id), bar=byId("slider");
let timer=null, i=0;
bar.max=data.frames.length-1;
byId("title").textContent=data.title;
function show(idx) {
  i=Math.max(0,Math.min(+bar.max,idx));bar.value=i;
  const [ticks,action,frame]=data.frames[i];
  byId("pic").src=frame;byId("step").textContent=(i+1)+" / "+data.frames.length;
  byId("time").textContent=ticks+" 刻";byId("action").textContent=action;
  if(i===+bar.max && timer) toggle();
}
function toggle(){
  if(timer){clearInterval(timer);timer=null;}else{if(i===+bar.max)show(0);timer=setInterval(()=>show(i+1),160);}
  byId("btn").textContent=timer?"暂停":"播放";
}
byId("btn").onclick=toggle;bar.oninput=()=>show(+bar.value);
document.onkeydown=e=>{if([" ","ArrowLeft","ArrowRight"].includes(e.key)){
 e.preventDefault();if(e.key===" ")toggle();else show(i+(e.key==="ArrowLeft"?-1:1));}};
show(0);
</script></html>'''


def preview(folder, dest):
    row = json.loads((folder/'episode.json').read_text())
    frames = []
    for chunk in row['chunks']:
        with np.load(folder/chunk) as d:
            for t,a,x in zip(d['ticks'], d['labels'], d['pov']):
                frames.append([int(t), MACROS[a], encode_frame(x)])
    payload = dict(title=f"{row['task']}　地图 {row['seed']}　{row['score']:g} 分", frames=frames)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/(row['tag']+'.html')).write_text(PAGE.replace('DATA', json.dumps(payload)))


if __name__ == '__main__':
    for arg in sys.argv[2:]:
        preview(Path(arg), Path(sys.argv[1]))
