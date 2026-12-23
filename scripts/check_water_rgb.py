"""Offline RGB ablation on existing public frames. No policy reruns or changed outcomes."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.day_navigation import Step, WaterState
from mc_rl.graded_agent import GradedAgent, grade
from mc_rl.terrain_observation import observe

NAV = ROOT/'runs/route4/nav'


def annotated():
    groups = defaultdict(dict)
    with (ROOT/'annotations/route4_paths.csv').open() as f:
        for row in csv.DictReader(f):
            version,seed,t = row['file'][:-4].rsplit('_',2)
            if len(seed)>4:
                version = 'day_'+version
            folder = NAV.parent/'p0'/('control_'+version)/'replays'
            replay, = folder.glob('*_'+seed+'.npz')
            groups[replay][int(t)] = row
    for path,labels in groups.items():
        with np.load(path) as archive:
            states = json.loads(str(archive['meta']))['trace']
            photos = archive['frames']
        for i,s in enumerate(states):
            if s['ticks'] in labels:
                yield labels.pop(s['ticks']),dict(s,air=s.get('air',300)),photos[i]
        assert not labels,path
        del photos


def sample_test():
    stats = defaultdict(Counter)
    elapsed = defaultdict(list)
    for i,(row,s,frame) in enumerate(annotated()):
        for rgb in (bool(i%2),not bool(i%2)):
            model = 'RGB' if rgb else 'N2'
            pose = Step.here(s)
            water = WaterState()
            start = perf_counter()
            view = observe(frame,s,pose,None,water,1.8,rgb=rgb)
            level,risk = grade(view,pose)
            elapsed[model].append((perf_counter()-start)*1000)
            if row['sample']=='interval':
                stats[model,'water'][row['water'],risk in ('water','swim')] += 1
                stats[model,'drop'][row['drop'],risk=='ledge'] += 1
            if row['sample'] in ('fall','high'):
                stats[model,row['sample']][risk] += 1
            if row['water']=='1' and row['sample'] not in ('dig','dig_extra'):
                stats[model,'water examples'][risk] += 1
    for key,value in stats.items():
        print(key,dict(value))
    for model,t in elapsed.items():
        print(model,len(t),'samples, median/p95 ms',np.percentile(t,[50,95]).round(3))


def replay(folder):
    """Reuse executed strides to reconstruct N2's jump range. Never replay agent actions."""
    rows = json.loads((folder/'result.json').read_text())['rows']
    agent = GradedAgent(None,None)
    agent.reset()
    water = [WaterState(),WaterState()]
    last = None
    for r in rows:
        frame = np.asarray(Image.open(folder/f"{r['t']}.png"))
        p = Step(r['t'],r['x'],r['y'],r['z'],r['yaw'],r['pitch'],r['phase'],r['macro'])
        distance = agent._range(agent.motion(p,last))
        risks = [grade(observe(frame,r,p,last,water[i],distance,rgb=bool(i)),p)[1]
                 for i in range(2)]
        last = p
        if risks[0]!=r['nav'].get('risk'):
            raise ValueError((folder,p.t,risks[0],r['nav']))
        yield r,risks


def hunting_test():
    counts = Counter()
    affected = defaultdict(set)
    with (NAV/'graded_v1/trials.csv').open() as f:
        for case in csv.DictReader(f):
            if case['version']!='N2':
                continue
            folder = NAV/case['source']/'{lane}_{round}_{version}'.format(**case)
            for r,(old,new) in replay(folder):
                counts[old,new] += 1
                if old=='water' or new=='water':
                    affected[old,new].add(folder.name)
                    if 'released' in r['events']:
                        print('release',folder.name,r['t'],old,'->',new)
    print('flat frames',sum(counts.values()),dict(counts))
    print('affected episodes',{k:len(v) for k,v in affected.items()})
    for run,lanes in [('graded_v1',['cliff','water','lava','wade']),
                      ('graded_targets_v1',['cliff','bank','lava_target','plateau'])]:
        for lane in lanes:
            counts = Counter(tuple(risks) for _,risks in replay(NAV/run/(lane+'_1_N2')))
            print(run,lane,dict(counts))


if __name__=='__main__':
    sample_test()
    hunting_test()
