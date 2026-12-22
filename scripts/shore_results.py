"""Evaluate real pitched water interventions and audit archived inputs separately."""
import argparse
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from mc_rl.day_safety import GroundView
from mc_rl.forager import water_ahead
from scripts.lookdown_report import BASE, MOVES, label, read, read_steps, rebound, save


PURSUIT = ('close_in', 'pursue', 'collect')
SIDES = {'turn_left_big': '左转', 'turn_right_big': '右转'}
OUT = BASE/'lookdown'


def archived_views():
    """Only observed frames preceding an actual pitched pursuit stride."""
    terrain = BASE/'terrain_b18'
    for r in read(terrain/'frames.csv'):
        if (r['stage'] == 'hunt' and r['phase'] in PURSUIT and r['action'] in MOVES
                and float(r['pitch']) > 12):
            with Image.open(terrain/'rgb'/r['file']) as im:
                yield r, np.asarray(im)
    for path in sorted((BASE.parent/'p0').glob('control_*/replays/*_820[5-8].npz')):
        version = path.parent.parent.name[8:]
        if version not in ('eat','hunt','hunt_guard'):
            continue
        trace = json.loads((path.parent.parent/(path.stem+'.trace')).read_text())
        actions = {t:(action, phase) for t, action, phase, *_ in trace}
        with np.load(path) as archive:
            shots = json.loads(str(archive['meta']))['trace']
            photos = None
            for j, (s, nxt) in enumerate(zip(shots, shots[1:])):
                if s['pitch'] <= 12 or nxt['macro'] not in MOVES:
                    continue
                tick = int(s['ticks'])
                action, phase = actions[tick]
                if phase not in PURSUIT:
                    continue
                if nxt['macro'] != action:
                    raise ValueError(f'Action misalignment at {path} {tick}')
                if photos is None:
                    photos = archive['frames']
                seed = path.stem[-4:]
                yield dict(version=version, seed=seed, tick=tick, phase=phase, action=action,
                           pitch=s['pitch'], file=f'{version}_{seed}_{tick}.png'), photos[j]
            del photos


def audit(root):
    """Extract all double/single positives for image review, without modifying source logs."""
    path = root/'archived'
    path.mkdir(exist_ok=True)
    rows = []
    for row, pov in archived_views():
        view = GroundView(pov)
        blue, center = bool(water_ahead(pov)), bool(view.water_path())
        if blue or center:
            Image.fromarray(pov).save(path/row['file'])
        fields = {k:row[k] for k in ('file','version','seed','tick','pitch','phase','action')}
        rows.append(dict(**fields, water=int(blue), path_water=int(center),
                         proposed=view.turn() if blue and center else ''))
    save(root/'archive.csv', rows)
    print('historical views',len(rows),'maps',len({r['seed'] for r in rows}),
          'both',sum(bool(r['proposed']) for r in rows))


def pitched(row):
    """Include the intercepted stride in the denominator for the patched policy."""
    return (row['shore'].get('source') == 'pursuit' or
            (row['pitch'] > 12 and row['phase'] in PURSUIT and row['action'] in MOVES))


def intervention(row):
    return (row['shore'].get('source') == 'pursuit' or
            (pitched(row) and int(row['water']) and int(row['path_water'])))


def signal(frame, r):
    """Recheck both logged flags on the image preceding a pursuit decision."""
    with Image.open(frame) as im:
        rgb = np.asarray(im)
    view = GroundView(rgb)
    if (bool(water_ahead(rgb)), bool(view.water_path())) != (int(r['water']), int(r['path_water'])):
        raise ValueError(f'Water signals disagree at {frame}')
    h, w = rgb.shape[:2]
    red, green, blue = rgb[h*5//8:h*7//8:4, w//4:3*w//4:4].astype(np.int16).transpose(2,0,1)
    wide = ((blue > red+36) & (blue > green+24)).mean()
    center = view.region(view.water, .59, .91, .38, .62).mean()
    bottom = view.region(view.water, .78, 1, .32, .68).mean()
    return dict(water=int(r['water']), path_water=int(r['path_water']),
                wide_pct=round(100*wide,2), center_pct=round(100*center,2),
                bottom_pct=round(100*bottom,2))


def follow(rows, index, horizon=80):
    initial = rows[index]
    t = initial['ticks']
    seq = []
    for r in rows[index:]:
        if r['stage'] != 'hunt' or r['end'] > t+horizon:
            break
        seq.append(r)
    away = next((int(r['end']-t) for r in seq if
                 math.hypot(r['end_x']-initial['x'], r['end_z']-initial['z']) >= 2), '')
    reacquire = next((int(r['ticks']-t) for r in seq[1:] if r['target'] != 'null'
                      and r['phase'] in ('track', 'close_in', 'strike')), '')
    return dict(follow=int(seq[-1]['end']-t) if seq else 0, away=away, seen_again=reacquire,
                min_air=min([initial['air']]+[r['end_air'] for r in seq]),
                loss=sum(max(0, r['life']-r['end_hp']) for r in seq),
                meat=max([initial['meat']]+[float(r['end_meat']) for r in seq])-initial['meat'])


def bank_spins(rows):
    """Six matching 60-degree water turns in place. Ignore pitch-only recovery."""
    count = 0
    turns = []
    for r in rows:
        if r['stage'] != 'hunt':
            turns.clear()
            continue
        if r['action'] == 'look_level':
            continue
        if r['phase'] != 'bank' or r['action'] not in SIDES or not int(r['water']):
            turns.clear()
            continue
        if turns and turns[-1]['action'] != r['action']:
            turns.clear()
        turns.append(r)
        if len(turns) == 6:
            first = turns[0]
            if (r['end'] - first['ticks'] <= 80 and
                    all(math.hypot(p['end_x']-first['x'], p['end_z']-first['z']) < 2
                        for p in turns)):
                count += 1
                turns.clear()
            else:
                turns.pop(0)
    return count


def check_prefix(rows, result):
    """Require a real action disagreement and reject post-divergence shadow rows."""
    first = None
    for r in rows:
        if r.get('stage') == 'setup':
            if r['other'] or r['ticks'] >= result['handoff']:
                raise ValueError('Invalid setup')
            continue
        if first is not None:
            if r['other'] or r['other_phase']:
                raise ValueError('Invalid shadow after divergence')
            continue
        if not r['other']:
            raise ValueError('Missing shadow before divergence')
        if r['action'] == r['other']:
            continue
        selected, alternate = r['action'], r['other']
        if result['active'] == 'after':
            selected, alternate = alternate, selected
        if result['active'] != 'guard' and (
                selected not in MOVES or alternate not in SIDES or not intervention(r)):
            raise ValueError(f'Unexpected divergence at {r["ticks"]}')
        first = int(r['ticks'])
    if result['first'] != first:
        raise ValueError('Invalid first difference')
    return first


def measure(folder, partial=False, signals=None):
    rows, result = incomplete(folder) if partial else read_steps(folder)
    if result['scenario'] == 'pickup':
        handoff = next((r for r in rows if r['stage'] != 'setup'), None)
        if handoff is None or result['handoff'] != handoff['ticks'] or abs(handoff['pitch']-30)>1:
            raise ValueError('Missing 30 degree handoff')
        for r in rows:
            if r['stage'] == 'setup':
                with Image.open(folder/f'{int(r["ticks"])}.png') as im:
                    im.verify()
    first = check_prefix(rows, result)
    for r in rows:
        r['meat'] = float(r['meat'])
        if result['active'] == 'guard' and r['phase'] == 'bank' and int(r['water']):
            r['shore'] = {'source':'level'}
    key = {k:result[k] for k in ('scenario','seed','active')}
    hunt = [r for r in rows if r['stage']=='hunt']
    entries, openings = [], []
    for i, r in enumerate(rows):
        if signals is not None and r['stage']=='hunt' and pitched(r):
            t = int(r['ticks'])
            frame = folder/f'{t}.png'
            signals.append(dict(**key, tick=t, pitch=r['pitch'], action=r['action'],
                                phase=r['phase'], other=r['other'], **signal(frame,r),
                                y=r['y'], next_y=r['end_y'], file=str(frame.relative_to(OUT))))
        if r['ticks'] == first:
            openings = [p for p in rows if first-16 <= p['ticks'] <= first+80]
        if r['stage'] != 'hunt' or not (intervention(r) or r['shore']):
            continue
        source = 'pursuit' if intervention(r) else r['shore']['source']
        if source == 'pursuit' and result['active'] == 'guard':
            source = 'candidate_only'
        item = dict(**key, tick=int(r['ticks']), source=source, pitch=r['pitch'], y=r['y'],
                    next_y=r['end_y'], x=r['x'], z=r['z'],
                    action=r['action'], phase=r['phase'], shadow=r['other'],
                    shadow_phase=r['other_phase'], **follow(rows,i))
        entries.append(item)
    summary = dict(**key, spawn=str(result['spawn']), end=result['end'],
                   pitched=sum(map(pitched, hunt)), first=first if first is not None else '',
                   vetoes=sum(r['shore'].get('source')=='pursuit' for r in hunt),
                   level=sum(r['shore'].get('source')=='level' for r in hunt),
                   rebounds=sum(rebound(a,b,c) for a,b,c in zip(hunt,hunt[1:],hunt[2:])),
                   spins=bank_spins(rows),
                   attacks=sum(r['action']=='attack' for r in hunt),
                   meat=result['meat'], loss=sum(max(0,r['life']-r['end_hp']) for r in rows),
                   min_air=min(r['end_air'] for r in rows),
                   last=result['stopped'] or result['end_stage'])
    if result['scenario'] == 'pickup':
        openings = [r for r in rows if r['stage'] != 'setup']
    return summary, entries, openings


def incomplete(folder):
    """Recover only flushed decisions. Do not manufacture a terminal row."""
    rows = read(folder/'steps.csv')
    expected = 0
    for r in rows:
        for k in ('ticks','end','x','y','z','pitch','air','life','end_x','end_y','end_z','end_hp','end_air'):
            r[k] = float(r[k])
        if r['ticks'] != expected or r['end'] <= expected:
            raise ValueError('Broken prefix')
        with Image.open(folder/f'{expected}.png') as im:
            im.verify()
        expected = int(r['end'])
        r['shore'] = json.loads(r['shore'])
    first = next((int(r['ticks']) for r in rows if r['other'] and r['other'] != r['action']), None)
    scenario, seed = folder.name.split('_')
    return rows, dict(active=folder.parent.name, scenario=scenario, seed=int(seed), first=first,
                      spawn=[float(rows[0][k]) for k in 'xyz'], end=expected, stopped='interrupted',
                      end_stage=rows[-1]['stage'], meat=float(rows[-1]['end_meat']))


def verify(folders):
    plans = [json.loads((p/'plan.json').read_text()) for p in folders]
    for p, plan in zip(folders, plans):
        if p.name != plan['active']:
            raise ValueError('Unmatched policy')
        for key, digest in plan['files'].items():
            if key.startswith('weights/'):
                source = BASE.parents[2]/key
            else:
                name = 'before.py' if key.startswith('runs/route4/b_review/') else Path(key).name
                source = p/'source'/name
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Snapshot changed: {source}')
    for k in ('trials','repeat','resolution','limit','commit','files'):
        if any(p[k] != plans[0][k] for p in plans[1:]):
            raise ValueError('Unmatched '+k)
    return plans[0]['trials']


def title(summary):
    run = dict(beach='岸边', hunt='狩猎', pickup='模拟拾取')[summary['scenario']]
    policy = dict(guard='原版固定右转', after='新转向＋低头拦截', before='仅新转向')[summary['active']]
    return f"{summary['seed']} · {run} · {policy}"


def card(folder, root, summary, entries, frames):
    event = next((r for r in frames if r['ticks'] == summary['first']), None)
    outcome = next((e for e in entries if e['tick'] == summary['first']), None)
    items = []
    for row in frames:
        t = int(row['ticks'])
        link = escape(os.path.relpath(folder/f'{t}.png',root))
        action = label(row['action'])
        emphasis = ' class="hit"' if t == summary['first'] else ''
        flags = ['有' if int(row[key]) else '无' for key in ('water', 'path_water')]
        items.append(f'<a{emphasis} href="{link}"><img loading="lazy" src="{link}" '
                     f'alt="{t} 刻">{t} · {action} · 高 {row["y"]:.1f}<br>'
                     f'<small>大范围水面 {flags[0]}　近处路径水面 {flags[1]}</small></a>')
    status = '中断片段 · 不计入完整局' if summary['last'] == 'interrupted' else '完整局'
    if event is None:
        return (f'<section><h3>{title(summary)} · {status}</h3>'
                f'<p>从接管开始两版动作一致。注意前进后仍可能滑行。</p><div>{"".join(items)}</div></section>')
    def latency(key):
        return str(outcome[key])+' 刻' if outcome[key] != '' else '未观察到'
    note = (f'随后观察 {outcome["follow"]} 刻。离开 2 格用时 {latency("away")}，'
            f'再次锁定目标用时 {latency("seen_again")}。') if outcome else ''
    return (f'<section><h3>{title(summary)} · {status}</h3>'
            f'<p>第 {summary["first"]} 刻视角 {event["pitch"]:.0f}°，实际选择 '
            f'<b>{label(event["action"])}</b>，另一版建议 {label(event["other"])}。'
            f'{note}</p><div>{"".join(items)}</div></section>')


def render(root, rows, cards, extra=(), fragments=(), partials=()):
    cols = dict(pitched='低头前进意图', first='首次分歧刻', vetoes='新增拦截',
                level='平视避水', rebounds='折返', spins='原地转圈', attacks='出手', meat='获肉',
                loss='损血', min_air='最低空气', end='结束刻')
    page = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>追猎避水实测</title><style>
body{background:#f1f5f4;color:#153634;font:16px/1.65 system-ui;max-width:1180px;margin:auto;padding:2vw}
article,section{background:white;border-radius:12px;padding:18px;margin:18px auto;overflow:auto}
table{width:100%;white-space:nowrap;border-collapse:collapse}th,td{padding:7px;text-align:right}
td:first-child{text-align:left}th{background:#e0eeea}tr{border-bottom:1px solid #ddd}
a{color:#00685c}div{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
div a{border:3px solid transparent;text-align:center}img{width:100%;display:block}
.hit{border-color:#d68529;background:#fff3e2}h3{margin:0}</style>
<h1>追猎时能否避开水面</h1>
<a href="scores.csv">逐局数据</a>　<a href="events.csv">水面事件</a>　<a href="signals.csv">低头前进时的两项水面检查</a>''']
    if extra:
        page.append('　<a href="challenge.csv">专项数据</a>　<a href="challenge_events.csv">专项事件</a>'
                    '　<a href="challenge_signals.csv">专项低头画面</a>')
    if fragments:
        page.append('　<a href="interrupted.csv">中断记录</a>')
    if partials:
        page.append('　<a href="interrupted_events.csv">中断前事件</a>')
    if (root/'archive.csv').exists():
        page.append('　<a href="archive.csv">历史画面复查</a>')
    page.append('<p>每次只由一版操控角色，另一版看到相同画面，在第一次动作不同后停止给建议。'
                '同地图重新出生的位置和动物分布会变。横线表示两版动作一直相同。'
                '连续转向可能都在同一处水边。空气值正常也可能站在浅水里。</p>')
    def table(group, heading, note):
        if not group:
            return
        page.append(f'<article><h3>{heading}</h3><p>{note}</p><table><tr><th>已知开发图</th>')
        page.append(''.join(f'<th>{name}</th>' for name in cols.values())+'</tr>')
        for r in group:
            page.append(f'<tr><td>{title(r)}</td>'+''.join(
                f'<td>{r[k] if r[k] != "" else "—"}</td>' for k in cols)+'</tr>')
        page.append('</table></article>')
    table(rows, '低头避水对照',
          f'{len(rows)} 局中有 {sum(r["first"] != "" for r in rows)} 局动作发生分歧。'
          '两版共用新转向。补丁在低头超过 12° 前进时检查两处水面信号。'
          '狩猎从正常环视开始，岸边开局推迟搜索猎物。')
    table([r for r in extra if r['scenario']=='pickup'], '岸边模拟拾取',
          '先按固定路线到沙滩，低头 30°，给两版相同的刚出手准备捡东西的记忆。'
          '此后它们根据真实画面自由行动。该项单列，不代表正常触发频率。')
    table([r for r in extra if r['active']=='guard'], '平视转向对照',
          '原版见水固定右转，另一版使用新转向。可和首表同场景的「仅新转向」行对照。')
    table(fragments, '中断片段', '只核对中断前实际完成的动作，单独列出。')
    page += ['<p>折返指避险后立即反向转回原朝向并再次避险。原地转圈指 80 刻内连续 6 次同向避水转弯，'
             '每次转弯后距起点均不足 2 格，中间允许抬头。离开 2 格只表示水平位移。'
             '图下的两项检查均对动作执行前的画面进行。狩猎低头前进时，两项同时有信号才拦截。</p>',
             '<h2>首次分歧与岸边模拟拾取的实机画面</h2><p>橙框标出首次分歧，点击可看原图。再次锁定的可能是另一只动物。</p>',
             *(cards or ['<p>没有观察到分歧。</p>'])]
    if (root/'archive.csv').exists():
        old = read(root/'archive.csv')
        matches = [r for r in old if r['proposed']]
        page.append(f'<section><h3>历史画面复查</h3><p>共 {len(old)} 次低头前进，其中 {len(matches)} 次同时满足两项检查。'
                    '以下展示至少有一项信号的画面。连续画面可能属于同一次遭遇，不能当作避险成功次数。</p><div>')
        for r in old:
            if not (int(r['water']) or int(r['path_water'])):
                continue
            link = 'archived/'+escape(r['file'])
            choice = '两项都触发' if r['proposed'] else '单项触发'
            page.append(f'<a href="{link}"><img loading="lazy" src="{link}" alt="历史回放">'
                        f'{escape(r["seed"])} · 第 {int(float(r["tick"]))} 刻 · {choice}</a>')
        page.append('</div></section>')
    page.append('</html>')
    (root/'index.html').write_text(''.join(page), encoding='utf-8')


def report(root, after, interrupted=(), challenge=None):
    before = root/'before'
    patched = after/'after'
    folders = [before, patched]
    folders.extend(p/'after' for p in interrupted)
    trials = verify(folders)
    scores, events, cards, partials, fragments, signals = [], [], [], [], [], []
    for mode, seed in trials:
        for arm in folders:
            folder = arm/f'{mode}_{seed}'
            partial = arm not in (before, patched)
            if partial and not (folder/'steps.csv').exists():
                continue
            summary, entries, frames = measure(folder, partial, None if partial else signals)
            if (summary['scenario'], summary['seed'], summary['active']) != (mode, seed, arm.name):
                raise ValueError(f'Wrong run at {folder}')
            if partial:
                fragments.append(dict(run=arm.parent.name, **summary))
                partials.extend(dict(run=arm.parent.name, **e) for e in entries)
            else:
                scores.append(summary)
                events.extend(entries)
            if frames:
                cards.append(card(folder,root,summary,entries,frames))
    save(root/'scores.csv',scores)
    save(root/'events.csv',events,None if events else ['scenario','seed','active','tick'])
    save(root/'signals.csv',signals,None if signals else ['scenario','seed','active','tick'])
    if partials:
        save(root/'interrupted_events.csv',partials)
    if fragments:
        save(root/'interrupted.csv',fragments)
    extra, additional, checks = [], [], []
    if challenge:
        jobs = verify([challenge])
        def policy(p):
            plan = json.loads((p/'plan.json').read_text())
            plan['files'].pop('scripts/shore_trial.py')
            return [plan[k] for k in ('files','commit','repeat','resolution','limit')]
        if policy(challenge) != policy(before):
            raise ValueError('Different controllers or game settings')
        for mode, seed, active in jobs:
            folder = challenge/active/f'{mode}_{seed}'
            summary, entries, frames = measure(folder, signals=checks)
            if (summary['scenario'], summary['seed'], summary['active']) != (mode, seed, active):
                raise ValueError(f'Wrong challenge case at {folder}')
            extra.append(summary)
            additional.extend(entries)
            if frames:
                cards.append(card(folder,root,summary,entries,frames))
        save(root/'challenge.csv',extra)
        save(root/'challenge_events.csv',additional,None if additional else ['scenario','seed','active','tick'])
        save(root/'challenge_signals.csv',checks,None if checks else ['scenario','seed','active','tick'])
    render(root,scores,cards,extra,fragments,partials)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--after', help='Separate directory for a full retry of the patched arm')
    parser.add_argument('--challenge', help='Extra scripted pickup and original steering controls')
    parser.add_argument('--interrupted', nargs='*', default=[], help='Separate partial case studies')
    parser.add_argument('--archive-only', action='store_true')
    args = parser.parse_args()
    if any(not name.isidentifier() for name in [args.run, args.after or args.run,
                                               args.challenge or args.run, *args.interrupted]):
        parser.error('Invalid name')
    if (args.after or args.run) in args.interrupted:
        parser.error('Do not use the same trial for completed and interrupted cases')
    if args.archive_only:
        audit(OUT/args.run)
    else:
        report(OUT/args.run, OUT/(args.after or args.run), [OUT/name for name in args.interrupted],
               OUT/args.challenge/'challenge' if args.challenge else None)
