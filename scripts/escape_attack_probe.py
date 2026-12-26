"""Establish whether the encounter occurs and is observable before training."""
import argparse
import json
import os
from pathlib import Path
import time

import cv2
import torch
from scripts.escape_pool import resources, slot_guard
from scripts.escape_scenarios import threat
from scripts.escape_course import EscapeCourse, SurviveDayWrapper, ensure_display, require_java8, delay_connection
from scripts.escape_trial import dump, sample


def run(root,scenes):
    while True:
        with slot_guard() as pending:
            j,mem,swap=resources()
            if j+len(pending)<3 and mem>5600 and swap<1024:
                pending[str(os.getpid())]=time.monotonic()
                break
        time.sleep(3)
    root.mkdir(parents=True,exist_ok=False)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    world=SurviveDayWrapper(EscapeCourse(885000,resolution=(512,512)).make(),
                            action_repeat=1,strip_reward=True)
    records=[]
    try:
        for seq,scene in enumerate(scenes):
            job=threat(scene,seq,'pilot')
            world.task.spec=job
            d=root/f'{seq}_{scene}'
            d.mkdir()
            dump(d/'spec.json',job)
            obs=world.reset()
            print('start',scene,job['seed'],flush=True)
            rows=[]
            with (d/'trace.jsonl').open('w') as f:
                for i in range(121):
                    im=obs['pov'][:,:,::-1]
                    row=dict(t=i,**sample(obs),texture=float(cv2.meanStdDev(im[300:460])[1].mean()))
                    rows.append(row)
                    print(json.dumps(row,default=lambda v:v.item()),file=f)
                    cv2.imwrite(str(d/f'{i}.jpg'),im,[1,86])
                    if row['life']<=0 or i==120:
                        break
                    obs,_,done,_=world.step(world.action_space.no_op())
                    if done:
                        break
            hits=[i for i,q in enumerate(rows) if i and q['life']<rows[i-1]['life']]
            item=dict(path=d.name,seed=job['seed'],first=rows[0]['life'],hits=hits,
                      min_hp=min(x['life'] for x in rows),last=rows[-1]['t'],texture=rows[20]['texture'] if len(rows)>20 else 0)
            records.append(item)
            dump(root/'events.json',records)
            print(item,flush=True)
            (root/'index.html').write_text("""<!doctype html><meta charset=utf-8><title>遇袭复现</title>
<style>body{max-width:920px;margin:28px auto;padding:12px;background:#101819;color:#e8eff0;font:16px/1.6 system-ui}input{width:62%}img{width:min(512px,96vw);display:block}button,select{padding:7px 12px}</style>
<h1>遇袭事件复现</h1><p>全程无动作，逐刻画面，伤害取生命变化。独立于正式对照。</p>
<select id=s></select><button id=p>播放</button><input id=t type=range min=0><p id=info></p><img id=im>
<script>const data="""+json.dumps(records)+""";let timer;for(const v of data)s.add(new Option(v.path,s.length));
function show(){let v=data[+s.value];t.max=v.last;im.src=v.path+'/'+t.value+'.jpg';info.textContent='第 '+t.value+' 刻　受击 '+(v.hits.join(', ')||'无')+'　最低生命 '+v.min_hp}
s.onchange=()=>{t.value=0;show()};t.oninput=show;p.onclick=()=>{if(timer){clearInterval(timer);timer=null;p.textContent='播放';return}p.textContent='暂停';timer=setInterval(()=>{t.value=(+t.value+1)%(+t.max+1);show()},70)};s.onchange()</script>""")
    finally:
        world.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--scenes',nargs='+',default=['off','spider','spider','rear','hole','low','sealed'])
    a=p.parse_args()
    run(a.out,a.scenes)
