"""Review V2 hunt decisions. Keep logged movement proposals separate from live outcomes."""
import argparse
from collections import deque
from html import escape
import json
import math

import numpy as np
from PIL import Image

from mc_rl.day_navigation import NavigationDay, Step, MOVES, stuck_reason
from mc_rl.day_safety import GroundView
from scripts.lookdown_report import label, read_steps, rebound, save
from scripts.shore_results import OUT, bank_spins, verify


CASES = {'hunt':'自然狩猎', 'beach':'沿岸狩猎', 'pickup':'模拟拾取', 'wade':'浅水起步'}


def archive(root):
    """Replay recorded RGB and history before each proposal, without inventing the next view."""
    rows = []
    for source in ('water_check/before', 'water_final/after', 'water_fixture/challenge/before',
                   'water_fixture/challenge/after', 'water_fixture/challenge/guard'):
        for path in sorted((OUT/source).glob('*/result.json')):
            folder = path.parent
            steps, summary = read_steps(folder)
            agent = NavigationDay(None, None)
            history = deque(maxlen=16)
            for r in steps:
                if r['stage'] != 'hunt':
                    continue
                p = Step.here(r)
                p.action, p.phase = r['action'], r['phase']
                last = history[-1] if history else None
                filename = folder/f'{int(p.t)}.png'
                with Image.open(filename) as image:
                    view = GroundView(np.asarray(image))
                mode = agent.water_state.update(p,view,int(r['water']),r['air'],last)
                p.swimming = mode == 'water'
                speed = agent.motion(p,last)
                reason = stuck_reason(history,p)
                history.append(p)
                agent.nav_log = {}
                agent.checked_pose = agent.inspection = None
                proposed = ''
                if p.action in MOVES:
                    proposed = agent.check_landing(r,p,view,speed,p.action)
                rows.append(dict(run=source, scenario=summary['scenario'], seed=summary['seed'],
                                 tick=int(p.t), pitch=p.pitch, old=p.action, phase=p.phase,
                                 mode=mode, stuck=reason or '', estimate=agent.nav_log.get('distance',''),
                                 water=agent.nav_log.get('landing',''), checked=proposed,
                                 event=agent.nav_log.get('event',''), frame=str(filename.relative_to(OUT))))
    if not rows:
        raise ValueError('No archived frames')
    save(root/'historical.csv',rows)
    print('history',len(rows),'jump proposals',sum(r['old']=='forward_jump' for r in rows),
          'extra checks',sum(r['event']=='inspect' for r in rows))


def replay(folder, detector):
    """Check the current policy up to the first changed action on a hunt recording."""
    from mc_rl.features import EpisodeMemory
    from mc_rl.prey_guard import GuardedPrey
    from mc_rl.woodland_v4 import angle, bearing

    steps, result = read_steps(folder)
    agent = NavigationDay(None, GuardedPrey(detector))
    agent.hunting = True
    mode = result['scenario']
    if mode == 'beach':
        agent.scan_left, agent.avoid = 0, 16
    memory = EpisodeMemory()
    record = dict(run=folder.parent.parent.name,scenario=mode,seed=result['seed'],
                  same=0,first='',previous='',current='',reason='')
    for r in steps:
        state = {k:float(r[k]) for k in 'ticks x y z pitch yaw life air food meat sky light'.split()}
        memory.observe(state)
        if r['stage'] == 'setup':
            continue
        if r['stage'] != 'hunt':
            break
        if mode == 'pickup' and not record['same']:
            agent.bearing, agent.pickup, agent.strikes = state['yaw'],3,1
        dx, dz = memory.spawn[0]-state['x'],memory.spawn[2]-state['z']
        state.update(home_rel=angle(bearing(dx,dz)-state['yaw']),dist=math.hypot(dx,dz),
                     damage_recent=memory.damage_recent,stuck=memory.stuck,sealed=0,
                     wooden_sword=0,wooden_pickaxe=0,hand='')
        with Image.open(folder/f'{int(r["ticks"])}.png') as frame:
            current = agent.choose({'pov':np.asarray(frame)},state)
        if current != r['action']:
            record.update(first=int(r['ticks']),previous=r['action'],current=current,
                          reason=agent.nav_log.get('event',agent.phase))
            break
        record['same'] += 1
    return record


def episode(folder):
    rows, result = read_steps(folder)
    if result['active'] != folder.parent.name or folder.name != f'{result["scenario"]}_{result["seed"]}':
        raise ValueError(f'Mismatched controller or map at {folder}')
    run = folder.parent.parent.name
    key = dict(run=run, version=result['active'], scenario=result['scenario'],seed=result['seed'])
    events = []
    changed = None
    start = result['handoff']
    if start is None:
        raise ValueError('Missing handoff')
    for r in rows:
        t = int(r['ticks'])
        if t < start:
            if r['stage'] != 'setup' or r['other']:
                raise ValueError('Invalid setup')
            with Image.open(folder/f'{t}.png') as frame:
                frame.verify()
            continue
        if r['stage'] == 'setup' or bool(r['other']) != (changed is None):
            raise ValueError('Invalid same-observation comparison')
        if changed is None and r['action'] != r['other']:
            changed = t
        nav = json.loads(r['nav'])
        events.append(dict(**key,tick=t,stage=r['stage'],phase=r['phase'],action=r['action'],
                           other=r['other'],other_phase=r['other_phase'],mode=nav.get('mode',''),
                           event=nav.get('event',''),reason=nav.get('reason',''),
                           proposed=nav.get('proposed',''),heading=nav.get('heading',''),
                           estimate=nav.get('distance',''),water=nav.get('landing',''),
                           y=r['y'],end_y=r['end_y'],end_air=r['end_air'],end_hp=r['end_hp'],
                           file=str((folder/f'{t}.png').relative_to(OUT))))
    if changed != result['first'] or not events or events[0]['tick'] != start:
        raise ValueError('Invalid first difference or missing decisions')
    active = [r for r in rows if r['ticks'] >= start]
    hunt = [r for r in active if r['stage']=='hunt']
    origin = active[0]
    away = max(math.hypot(r['end_x']-origin['x'],r['end_z']-origin['z']) for r in active)
    first = next((e for e in events if e['tick']==changed),{})
    summary = dict(**key,handoff=start, end=result['end'], first=changed if changed is not None else '',
                   active=first.get('action',''), shadow=first.get('other',''),
                   checks=sum(e['event']=='inspect' for e in events),
                   veto=sum(e['event']=='veto' for e in events),
                   swim=sum(e['event']=='swim_out' for e in events),
                   walking=sum(e['event']=='route_walk' for e in events),
                   exits=sum(e['event']=='exit' for e in events),
                   failures=sum(e['event']=='no_route' for e in events),
                   reversals=sum(rebound(a,b,c) for a,b,c in zip(hunt,hunt[1:],hunt[2:])),
                   spins=bank_spins(hunt), distance=round(away,2), height=round(origin['y'],2),
                   end_height=round(active[-1]['end_y'],2),
                   damage=sum(max(0,r['life']-r['end_hp']) for r in active),
                   min_air=min(r['end_air'] for r in active), meat=result['meat'],
                   stage=result['end_stage'])
    return summary, events


def show(root,scores,groups):
    columns = dict(handoff='接管刻',end='结束刻',first='首次分歧',checks='落脚复看',veto='落脚拦截',
                   swim='游向岸边',walking='脱困步行',exits='脱困结束',failures='未找到出路',
                   distance='最远位移',damage='损血',min_air='最低空气')
    page = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V2 追猎避险实机复查</title><style>
body{background:#f4f6f5;color:#182f30;max-width:1220px;margin:auto;font:16px/1.65 system-ui;padding:2vw}
section,article{background:white;padding:18px;border-radius:12px;margin-bottom:20px;overflow:auto}
table{border-collapse:collapse;white-space:nowrap;width:100%}th,td{text-align:right;padding:8px}
th{background:#dfefea}td:first-child{text-align:left}tr{border-bottom:1px solid #ddd}
a{color:#006250}div{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:10px}
div a{text-align:center;border:3px solid transparent}img{width:100%;display:block}
.hit{border-color:#cc7d27;background:#fff6e8}h3{margin:0}summary{cursor:pointer}</style>
<h1>V2 追猎避险实机复查</h1>
<a href="scores.csv">逐局统计</a>　<a href="events.csv">分步记录</a>''']
    if (root/'recheck.csv').exists():
        page.append('　<a href="recheck.csv">当前代码重放</a>')
    if (root/'historical.csv').exists():
        page.append('　<a href="historical.csv">旧画面单步检查</a>')
    page.append('<p>每局由表中版本实际操作，另一版只在首次动作分歧前及当时给出建议。'
                '表内只统计接管后的动作。游向岸边、脱困步行均为动作次数。'
                '脱困结束按移动距离或连续干燥画面判断，需结合原图确认。'
                '最远位移是距离接管点的最大水平距离，单位为格。</p><article><table><tr><th>开发图</th>')
    page.append(''.join(f'<th>{v}</th>' for v in columns.values())+'</tr>')
    def name(r):
        return f'{escape(r["version"].upper())} · {r["seed"]} · {CASES[r["scenario"]]}'
    for r in scores:
        page.append('<tr><td>'+name(r)+'</td>'+''.join(
            f'<td>{r[k] if r[k]!="" else "—"}</td>' for k in columns)+'</tr>')
    page.append('</table></article>')
    modes = dict(land='陆地', bank='岸边', water='水中')
    names = dict(route_scan='找出路', route_walk='沿干地走', route_end='结束脱困', swim_out='游向岸边',
                 landing='复看落脚点', survey='搜索猎物', explore='探索', bank='水岸转向',
                 inspect='低头观察', site='选址', ledge='防跌落', steer='纠正方向')
    for r,group in zip(scores,groups):
        msg = ('两版没有动作分歧。' if r['first']=='' else
               f'第 {r["first"]} 刻实际{label(r["active"])}，另一版建议{label(r["shadow"])}。')
        page.append(f'<section><h3>{name(r)}</h3><p>{msg}点击原图可放大。橙框标出首次分歧。</p><div>')
        for e in group:
            link = escape('../'+e['file'])
            cls = ' class="hit"' if e['tick']==r['first'] else ''
            note = modes.get(e['mode'],'')+' '+names.get(e['phase'],escape(e['phase']))
            page.append(f'<a{cls} href="{link}"><img loading="lazy" src="{link}" alt="第 {e["tick"]} 刻">'
                        f'{e["tick"]} · {label(e["action"])} · 高 {e["y"]:.1f}<br><small>{note}</small></a>')
        page.append('</div></section>')
    (root/'index.html').write_text(''.join(page)+'</html>',encoding='utf-8')


def report(root, runs, version, recheck=False):
    scores, groups, prefixes = [], [], []
    if recheck:
        from mc_rl.day_vision import DayVision
        detector = DayVision(OUT.parents[3]/'weights/prey.torchscript')
    reference = None
    for name in runs:
        path = OUT/name/version
        trials = verify([path])
        plan = json.loads((path/'plan.json').read_text())
        config = [plan[k] for k in ('files','commit','limit','repeat','resolution')]
        if reference is not None and reference != config:
            raise ValueError('Do not combine different policies or settings')
        reference = config
        for mode,seed in trials:
            folder = path/f'{mode}_{seed}'
            if not (folder/'result.json').exists():
                print('incomplete, excluded:',folder)
                continue
            summary, events = episode(folder)
            if recheck:
                prefixes.append(replay(folder,detector))
            scores.append(summary)
            groups.append(events)
    if not scores:
        raise ValueError('No complete episodes')
    if prefixes:
        save(root/'recheck.csv',prefixes)
    save(root/'scores.csv',scores)
    save(root/'events.csv',[e for group in groups for e in group])
    show(root,scores,groups)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',nargs='+',default=[])
    parser.add_argument('--version',choices=['v1','v2'],default='v2')
    parser.add_argument('--out',required=True)
    parser.add_argument('--recheck',action='store_true')
    parser.add_argument('--history',action='store_true')
    args = parser.parse_args()
    if not args.run and not args.history:
        parser.error('Provide --run or --history')
    if any(not name.isidentifier() for name in args.run+[args.out]):
        parser.error('Use directory names only')
    root = OUT/args.out
    root.mkdir(exist_ok=True)
    if args.history:
        archive(root)
    if args.run:
        report(root,args.run,args.version,args.recheck)
