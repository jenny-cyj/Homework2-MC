"""Audit H5.1 handovers, retaining the expert-only attempts in the report."""
import argparse
import json
from collections import Counter
from math import hypot
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.h51_handoff import DEST, SEEDS
from scripts.report_h5 import OUT, new_clip, write_csv, digest, BASE_LIMIT


def pitch_loop(rows):
    """Longest near-stationary lock with repeated pitch resets, for replay review."""
    best = None
    for i, start in enumerate(rows):
        if start['lock'] is None or start['phase'] != 'check_ground':
            continue
        checks = 0
        for r in rows[i:]:
            if (r['lock'] != start['lock'] or r['strike'] or r['hazard']
                    or hypot(r['x']-start['x'], r['z']-start['z']) > .35):
                break
            checks += r['phase'] == 'check_ground'
            duration = r['t']-start['t']
            if checks >= 3 and duration >= 80 and (best is None or duration > best['ticks']):
                best = dict(start=start['t'], ticks=duration, checks=checks)
    return best


def guide_frames(data, clip):
    """A failed setup has no student time axis. Use the original teacher clock."""
    frames = []
    for row in data['teacher']:
        t = int(row['t'])
        if t % 80:
            continue
        image = DEST/str(data['seed'])/f"guide_{row['t']}.png"
        with Image.open(image) as im:
            assert im.mode == 'RGB' and im.size == (512,512)
            im.verify()
        frames.append(dict(t=t, phase='专家引导', macro=row['macro'], hp=row['life'],
                           meat=row['meat'], img=str(image.relative_to(OUT))))
    clip['frames'][-1]['t'] = int(data['search'])
    clip['frames'] = frames + clip['frames']


def audit(data, plan):
    clip = new_clip(data, plan, DEST)
    s = clip['summary']
    guide = data['teacher']
    assert [x['t'] for x in guide] == list(range(0,s['search'],8))
    seen = [x['nearest'][0] for x in guide if x['nearest']]
    s['guide_nearest'] = round(min(x['distance'] for x in seen),2) if seen else None
    s['guide_candidate_steps'] = len(seen)
    s['guide_eligible_range'] = sum(2 <= x['distance'] <= 6 for x in seen)
    s['meat600'] = data.get('meat600')
    s['extra_ticks'] = max(0,s['ticks']-BASE_LIMIT) if s['handoff'] else None
    s['checks'] = data.get('checkpoints',[])
    s['hazard_types'] = dict(Counter(x['hazard'] for x in data.get('rows',[]) if x['hazard']))
    s['pitch_loop'] = pitch_loop(data.get('rows',[]))
    if s['timeout'] and s['first_target'] is None and data['checkpoints'][-1]['reason']=='lost':
        s['stop'] = '全程未锁定'
    if not s['handoff']:
        guide_frames(data, clip)
    return clip


def totals(results):
    live = [s for s in results if s['handoff']]
    return dict(worlds=len(results), handed=len(live), no_contact=len(results)-len(live),
                detected=sum(s['first_target'] is not None for s in live),
                swung=sum(bool(s['strikes']) for s in live),
                pickups600=sum(bool(s['meat600']) for s in live),
                pickups=sum(bool(s['meat']) for s in live),
                meat600=sum(s['meat600'] for s in live), meat=sum(s['meat'] for s in live),
                extended=sum(bool(s['extra_ticks']) for s in live),
                extra_ticks=sum(s['extra_ticks'] for s in live),
                hazard_worlds=sum(bool(s['hazards']) for s in live),
                hurt=sum(s['min_hp']<s['start_hp'] for s in live),
                climbs=sum(bool(s['climb_try']) for s in live),
                flanks=sum(bool(s['flank']) for s in live),
                pitch_loops=sum(bool(s['pitch_loop']) for s in live))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    plan = json.loads((DEST/'plan.json').read_text())
    assert plan['seeds'] == SEEDS and plan['version'] == 'H5.1'
    for path, expected in plan['files'].items():
        assert digest(ROOT/path) == expected, path
    clips, decisions = [], []
    for seed in SEEDS:
        path = DEST/str(seed)/'result.json'
        if args.partial and not path.is_file():
            continue
        data = json.loads(path.read_text())
        assert data['seed'] == seed
        clip = audit(data, plan)
        clips.append(clip)
        for r in data.get('rows', []):
            decisions.append(dict(seed=seed, tick=r['t'], phase=r['phase'], action=r['macro'],
                                  hazard=r['hazard'], attack=r['strike'], lock=r['lock'],
                                  side=r['side'], events='|'.join(r['events']), target=r['target']))
    if not clips:
        parser.error('No complete worlds')
    results = [c['summary'] for c in clips]
    name = 'h51_preview' if args.partial else 'h51_new'
    summary = totals(results)
    write_csv(name, results)
    write_csv(name+'_summary', [summary])
    write_csv(name+'_decisions', decisions)
    page = Path(__file__).with_name('aim_view.html').read_text()
    page = page.replace('__CLIPS__',json.dumps(clips,ensure_ascii=False))
    page = page.replace('__CSV__',name+'.csv').replace('__WINDOWS__',name+'_decisions.csv')
    (OUT/(name+'.html')).write_text(page, encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
