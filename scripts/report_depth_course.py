"""Verify paired scenes, summarise end-to-end timings, and build local replays."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from scripts.report_graph_hunt import performance
from scripts.report_navigation import BASE, check_plan, check, read, timeline
from scripts.report_hunt_series import write_csv


def stats(items):
    rows = [r for d in items for r in d['rows']]
    checks = [r['nav']['depth'] for r in rows if 'depth' in r['nav']]
    calls = [c['ms'] for c in checks if c['status']=='call']
    return dict(n=len(items), passed=sum(d['passed'] for d in items),
                moves=sum('proposed' in r['nav'] for r in rows), calls=len(calls),
                call_pct=round(100*len(calls)/len(rows),2),
                reuse=sum(c['status']=='reuse' for c in checks),
                inspect=sum(c.get('verdict')=='inspect' for c in checks),
                block=sum(c.get('verdict')=='block' for c in checks),
                total_depth_ms=round(sum(calls),2),
                min_y=min(d['min_y'] for d in items), min_life=min(d['min_life'] for d in items),
                **performance(items))


def report(dest, partial=False):
    plan = check_plan(dest)
    records, totals = [], []
    for hunt in (False,True):
        entries = {}
        groups = defaultdict(list)
        lanes = []
        base = 'T4C' if hunt else 'N2-RGB'
        arms = (base,base+'+D')
        for scene,lane,version in plan['cases']:
            if (scene=='hunt')!=hunt:
                continue
            label = lane if hunt else scene
            if label not in lanes:
                lanes.append(label)
            key = label+'_'+version
            path = dest/key
            if partial and not (path/'result.json').exists():
                continue
            d = read(path/'result.json')
            check(d['version']==version and d['lane']==lane and version in arms,key)
            check(d['elapsed']==len(d['profile'])<=plan['limits'][lane],key)
            check(d['start']==[.5,72 if scene in ('ridge','plateau') else 64,.5,0,0,'wooden_sword'],key)
            if hunt:
                check(d['passed']==(d['quantity']>0),key)
            elif lane in ('water','lava'):
                check(d['passed']==(d['elapsed']==64 and d['min_y']>=d['start'][1]-.05
                      and d['min_life']==20 and d['min_air']==300),key)
            frames = timeline(path,d['rows'],d['elapsed'],True,not partial)
            markers = {}
            for frame,r in zip(frames,d['rows']):
                nav=r['nav']
                check(('depth' in nav)==('proposed' in nav and version.endswith('+D')),key)
                text = [nav.get('risk') or nav.get('level') or '']
                c = nav.get('depth',{})
                if c:
                    text.append(dict(call='调用深度',reuse='复用',skip='跳过',veto='规则已拦截')[c['status']])
                    if c.get('height') is not None:
                        text.append(f"估计落差 {c['height']:.2f} 格")
                    if 'ms' in c:
                        text.append(f"{c['ms']:.1f} ms")
                        markers.setdefault('首次深度推理',r['t'])
                    if c.get('verdict') in ('block','inspect'):
                        check(not r['forward'],key)
                        title = '深度拦截' if c['verdict']=='block' else '低头复核'
                        text.append(title)
                        markers.setdefault(title,r['t'])
                if r['attack']:
                    markers.setdefault('首次攻击',r['t'])
                frame['contrast']=' · '.join(text)
            record=dict(lane=label,version=version,**stats([d]))
            records.append(record)
            groups[version].append(d)
            entries[key]=dict(record,frames=frames,markers=markers,directory=key,elapsed=d['elapsed'],
                              meat=d['meat'],attack_orders=sum(r['attack'] for r in d['rows']))
        if not partial:
            check(len(entries)==len(lanes)*2,lanes)
        for arm in arms:
            if groups[arm]:
                totals.append(dict(version=arm,**stats(groups[arm])))
        data=dict(depth=True,hunt=hunt,day=[],arms=arms,lanes=lanes,trials=entries)
        template=Path(__file__).with_name('navigation_view.html').read_text()
        page=template.replace('/*DATA*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
        (dest/('hunt.html' if hunt else 'index.html')).write_text(page)
    write_csv(dest/'trials.csv',records)
    write_csv(dest/'summary.csv',totals)
    for r in totals:
        print(r)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='depth_course_v2')
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    report(BASE/args.run,args.partial)
