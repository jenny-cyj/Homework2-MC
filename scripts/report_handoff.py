"""Check the teacher/student boundary, replay H3 decisions and count meat pickups."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_aim import OUT, write_csv, turn

BASE = OUT/'handoff'
ANIMAL = dict(Pig='猪',Chicken='鸡',Cow='牛',Sheep='羊',Rabbit='兔')
STOP = dict(no_contact='未交接',setup_done='接管前结束',preexisting_meat='接管前获肉',
            limit='600 刻到时',meat='获肉',death='死亡',retired='转庇护')


def summarize(data,plan):
    c = data['contact']
    guide = data['teacher']
    assert data['search']<=plan['search']
    assert all(r['macro'] not in ('attack','chop','dig_down') and not r['meat'] for r in guide)
    rows = data.get('rows',[])
    assert bool(rows)==bool(c)
    attacks = [r['t'] for r in rows if r['strike']]
    boxes = [r['t'] for r in rows if r['target']]
    if c:
        assert 2<=c['distance']<=6 and abs(c['dy'])<=1.8
        assert max(abs(c[k]) for k in ('yaw_error','pitch_error'))<=22
        assert rows[0]['t']==0 and rows[0]['hand']=='wooden_sword'
        assert all(not r['meat'] for r in rows)
        assert all(a['t']+a['planned']==b['t'] for a,b in zip(rows,rows[1:]))
        assert rows[-1]['t']<data['elapsed']<=min(plan['limit'],rows[-1]['t']+rows[-1]['planned'])
        assert attacks==data['attacks'] and all(b-a>=16 for a,b in zip(attacks,attacks[1:]))
        assert (data['stop']=='meat')==bool(data['meat'])
        if data['stop']=='limit':
            assert data['elapsed']==plan['limit']
    return dict(seed=data['seed'],version='H3',handoff=bool(c),search=int(data['search']),
                animal=ANIMAL[c['kind']] if c else None,
                distance=round(c['distance'],2) if c else None,
                first_target=boxes[0] if boxes else None,visible_decisions=len(boxes) if c else None,
                strikes=len(attacks) if c else None,first_strike=attacks[0] if attacks else None,
                hazards=sum(bool(r['hazard']) for r in rows) if c else None,
                ticks=data.get('elapsed'),meat=data.get('meat'),
                start_hp=data.get('initial_hp'),min_hp=data.get('min_hp'),
                stop=STOP.get(data['stop'],data['stop']),
                seconds=data['seconds'],setup_seconds=data['setup_seconds'])


def replay(data,summary,folder='handoff'):
    frames = []
    rows = data.get('rows',[])
    for i,r in enumerate(rows):
        rotation = [round(x,2) for x in turn(r,rows[i+1])] if i+1<len(rows) else None
        frames.append(dict(t=r['t'],phase=r['phase'],macro=r['macro'],box=r['target'],
                           strike=r['strike'],hp=r['life'],meat=r['meat'],rotation=rotation))
    frames.append(dict(t=summary['ticks'] or 0,phase=summary['stop'],macro='结束',
                       hp=data.get('final_hp','—'),meat=data.get('meat','—')))
    for frame in frames:
        stem = str(frame['t']) if rows else 'no_contact'
        frame['img'] = f"{folder}/{summary['seed']}/{stem}.png"
        with Image.open(OUT/frame['img']) as im:
            assert im.mode=='RGB' and im.size==(512,512)
            im.verify()
    return dict(summary=summary,frames=frames)


def redetect(results):
    """Offline only. Check whether a missed first frame had raw YOLO proposals."""
    import numpy as np
    import torch
    from mc_rl.day_vision import DayVision
    from mc_rl.prey_guard import wolf_like
    from mc_rl.hunter import choose_prey
    torch.set_num_threads(1)
    detector = DayVision(ROOT/'weights/prey.torchscript')
    for s in results:
        if not s['animal']:
            continue
        with Image.open(BASE/str(s['seed'])/'0.png') as image:
            frame = np.array(image)
        raw = detector.candidates(frame,.01)
        accepted = [b for b in raw if b[4]>.16 and not wolf_like(frame,b)]
        chosen = choose_prey(accepted,0,None)
        yield dict(seed=s['seed'],animal=s['animal'],max_conf=max((b[4] for b in raw),default=None),
                   proposals_over_001=len(raw),after_guard=len(accepted),
                   selected_offline=bool(chosen),selected_live=s['first_target']==0,
                   proposals=raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--redetect',action='store_true')
    args=parser.parse_args()
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['files']==json.loads((OUT/'holdout/plan.json').read_text())['files']
    for name,digest in {**plan['files'],'scripts/h3_handoff.py':plan['script']}.items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    clips,results,events = [],[],[]
    for seed in plan['seeds']:
        path=BASE/str(seed)/'result.json'
        if args.partial and not path.exists():
            continue
        data=json.loads(path.read_text())
        assert seed==data['seed']
        s=summarize(data,plan)
        results.append(s)
        clips.append(replay(data,s))
        events.extend(dict(seed=seed,tick=r['t'],phase=r['phase'],macro=r['macro'],
                           hazard=r['hazard'],strike=int(r['strike']),target=r['target'])
                      for r in data.get('rows',[]))
    if not results:
        parser.error('No completed attempts yet')
    name='handoff_preview' if args.partial else 'handoff'
    write_csv(name,results)
    if args.redetect:
        write_csv(name+'_first',list(redetect(results)))
    write_csv(name+'_decisions',events)
    page=Path(__file__).with_name('aim_view.html').read_text()
    page=page.replace('__CLIPS__',json.dumps(clips,ensure_ascii=False))
    page=page.replace('__CSV__',name+'.csv').replace('__WINDOWS__',name+'_decisions.csv')
    (OUT/(name+'.html')).write_text(page,encoding='utf-8')
    print(len(results),'attempts',sum(bool(r['animal']) for r in results),'handovers',
          sum(bool(r['meat']) for r in results),'pickups')


if __name__=='__main__':
    main()
