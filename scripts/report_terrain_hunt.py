"""Check trajectory coverage, depth scheduling, scores and the saved replay frames."""
import argparse
from collections import defaultdict
import json
from xml.etree import ElementTree
from pathlib import Path

from scripts.report_depth_course import stats
from scripts.report_hunt_series import write_csv
from scripts.report_navigation import BASE, check_plan, check, read, timeline

ARMS = ('T4C','D12','D30')


def audit(path, scene, arm, plan, verify):
    d = read(path/'result.json')
    rows = d['rows']
    steps = read(path/'steps.json')
    check(d['start']==[.5,64,.5,0,plan['pitch'][scene],'wooden_sword'],path)
    check(d['lane']=='cow' and d['version']==arm,path)
    check(len(steps)==d['elapsed']==len(d['profile'])<=plan['limit'],path)
    check(d['passed']==(d['quantity']>0) and steps[-1]['beef']==d['quantity'],path)
    check(not any(p['beef'] for p in steps[:-1]),path)
    for k in ('life','air','y'):
        check(d['min_'+k]==min([64 if k=='y' else 20 if k=='life' else 300]+
                                [p[k] for p in steps]),(path,k))
    frames = timeline(path,rows,d['elapsed'],True,verify)
    marks = {}
    for f,r in zip(frames,rows):
        t = r['t']
        if t:
            check(all(abs(steps[t-1][k]-r[k])<1e-4 for k in ('x','y','z','yaw','pitch')), (path,t))
        nav = r['nav']
        check(('depth' in nav)==('proposed' in nav and arm!='T4C'),(path,t))
        c = nav.get('depth',{})
        note = [f"俯角 {r['pitch']:.1f}°", f"高度 {r['y']:.1f}",nav.get('risk') or '']
        if c:
            note.append(dict(call='调用深度',veto='规则拦截',reuse='复用',skip='跳过')[c['status']])
            if c.get('trigger')=='down':
                check((r['pitch']>12 if arm=='D12' else r['pitch']>=30), (path,t))
            if c.get('height') is not None:
                note.append(f"估计落差 {c['height']:.2f} 格")
            if c.get('verdict') in ('block','inspect'):
                check(not r['forward'],(path,t))
                title = '深度拦截' if c['verdict']=='block' else '低头复核'
                note.append(title)
                marks.setdefault(title,t)
        if r['macro']=='attack':
            marks.setdefault('首次攻击',t)
        if r['lock'] is not None:
            marks.setdefault('首次锁定',t)
        if nav.get('event')=='divert':
            marks.setdefault('避险转向',t)
        if r['y']<63.9:
            marks.setdefault('低于起点',t)
        if r['life']<20:
            marks.setdefault('受伤',t)
        if 'released' in r['events']:
            marks.setdefault('释放目标',t)
        if 'search_expired' in r['events']:
            marks.setdefault('搜索超时',t)
        f['contrast']=' · '.join(filter(None,note))
    entry = dict(lane=scene,version=arm,**stats([d]),elapsed=d['elapsed'],meat=d['quantity'],
                 progress=round(max(p['z'] for p in steps)-.5,2),min_air=d['min_air'],
                 attack_orders=sum(r['macro']=='attack' for r in rows),
                 first_lock=marks.get('首次锁定'),first_attack=marks.get('首次攻击'),
                 releases=sum('released' in r['events'] for r in rows),
                 down=sum(r['nav'].get('depth',{}).get('trigger')=='down' for r in rows),
                 mid_pitch=sum(12<r['pitch']<30 and 'proposed' in r['nav'] for r in rows),
                 water=sum(r['nav'].get('risk')=='water' for r in rows),
                 divert=sum(r['nav'].get('event')=='divert' for r in rows),
                 above=any(p['y']>=65.99 and p['z']>=4 for p in steps),
                 far_bank=any(p['z']>=5 and p['y']>=63.95 for p in steps))
    track = [[.5,.5,0]] + [[round(s[k],3) for k in ('x','z','yaw')] for s in steps]
    return d,entry,dict(entry,frames=frames,markers=marks,directory=path.name,track=track)


def diagram(xml):
    root = ElementTree.fromstring('<layout>'+xml+'</layout>')
    blocks = []
    for block in root.findall('DrawCuboid'):
        kind = block.get('type')
        x,z,x2,z2,y = (int(block.get(k)) for k in ('x1','z1','x2','z2','y2'))
        if kind=='grass' and y>63:
            kind = 'high' if y==65 else 'step'
        if kind in ('water','air','log','high','step'):
            blocks.append([x,z,x2+1-x,z2+1-z,kind])
    cow = root.find('DrawEntity')
    return dict(blocks=blocks,spawn=[float(cow.get(k)) for k in ('x','z')])


def offline_boxes(dest):
    """Recheck the opening and selected rejected frames without tracking state."""
    import torch
    import numpy as np
    from PIL import Image
    from mc_rl.day_vision import DayVision
    from mc_rl.hunter import choose_prey
    from mc_rl.prey_guard import wolf_like
    torch.set_num_threads(1)
    model = DayVision(Path(__file__).resolve().parents[1]/'weights/prey.torchscript',device='cpu')
    samples = []
    for _,scene,mode in check_plan(dest)['cases']:
        if scene not in ('river','grove'):
            continue
        path = dest/f'{scene}_{mode}'
        for r in read(path/'result.json')['rows']:
            if not (scene=='river' and r['t']<=16 or scene=='grove' and 'reject_other' in r['events']):
                continue
            with Image.open(path/f"{r['t']}.png") as im:
                frame = np.asarray(im.convert('RGB'))
            raw = model.candidates(frame,.001)
            boxes = [b for b in raw if b[4]>.16 and not wolf_like(frame,b)]
            samples.append(dict(trial=path.name,t=r['t'],best=round(raw[0][4],4) if raw else 0,
                                after_filter=len(boxes),eligible=choose_prey(boxes,r['yaw'],None) is not None,
                                lock=r['lock'],risk=r['nav'].get('risk')))
    write_csv(dest/'box_check.csv',samples)


def report(dest, partial=False):
    plan = check_plan(dest)
    records, entries, groups = [],{},defaultdict(list)
    lanes = list(plan['pitch'])
    check({(s,a) for _,s,a in plan['cases']}=={(s,a) for s in lanes for a in ARMS},dest)
    for _,scene,arm in plan['cases']:
        key = scene+'_'+arm
        if partial and not (dest/key/'result.json').exists():
            continue
        d,record,entries[key] = audit(dest/key,scene,arm,plan,not partial)
        records.append(record)
        groups[arm].append(d)
    if not entries:
        return
    totals = [dict(version=v,**stats(ds),attacked=sum(any(r['attack'] for r in d['rows']) for d in ds),
                   damaged=sum(d['min_life']<20 for d in ds)) for v,ds in groups.items()]
    write_csv(dest/'trials.csv',records)
    write_csv(dest/'summary.csv',totals)
    data=dict(terrainHunt=True,layouts={s:diagram(plan['layouts'][s]) for s in lanes},depth=True,day=[],arms=ARMS,lanes=lanes,trials=entries)
    template=Path(__file__).with_name('navigation_view.html').read_text()
    page=template.replace('/*DATA*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
    (dest/'index.html').write_text(page)
    for r in totals:
        print(r['version'],r['passed'],r['n'],r['calls'],r['decisions'],r['damaged'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run',default='terrain_hunt_v1')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--boxes',action='store_true',help='Separately re-score selected river and grove frames')
    args=p.parse_args()
    report(BASE/args.run,args.partial)
    if args.boxes:
        offline_boxes(BASE/args.run)
