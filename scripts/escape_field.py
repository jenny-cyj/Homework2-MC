"""Predeclared E1 field checks. Prior dry trajectories supply independent reference paths."""
from pathlib import Path
import argparse

from scripts.escape_course import enqueue
from scripts.escape_layouts import layout

# Start and observed prior dry segment. These are transfer probes, not blind seeds.
NATURAL = [
    ('leaf_shelf',7342195,[-122.5,70,233.5,240,0],71,'water_05_u2/68-233'),
    ('sand_steps',68043519,[202.5,64,-194.5,30,0],66,'water_12_u2/232-355'),
    ('birch_bank',42195365,[153.5,63,253.5,345,0],64,'water_17_u2/248-321'),
    ('ridge',73812503,[-248.5,63,197.5,225,0],65,'water_18_u2/198-309'),
]


def field():
    for name,seed,pose,height,source in NATURAL:
        for arm in ['u2','rule','ppo']:
            yield dict(task='E1',lane=name,seed=seed,variant=0,group='field',kind='natural',
                       pose=pose,inventory=[],surface=height,outside=4.5,limit=240,
                       prior=source,revision=4,arm=arm)


def validation(penalty=False):
    for k,v in [('pit',2),('trench',1),('corner',0),('brush',2)]:
        for arm in (['ppo'] if penalty else ['u2','rule','ppo']):
            yield dict(layout(k,v,'valid'),arm=arm,revision=4,group='penalty_valid' if penalty else 'valid')


def ablation():
    for name,v in [('pit',0),('pit',2),('brush',0),('trench',1),('trench',2),('brush',2)]:
        yield dict(layout(name,v,'dev'),arm='ppo',revision=4,group='penalty')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('experiment',choices=['field','penalty','valid','penalty_valid'])
    a=p.parse_args()
    if a.experiment=='field':
        enqueue(a.out,field(),a.model,'11')
    elif 'valid' in a.experiment:
        penalty=a.experiment=='penalty_valid'
        enqueue(a.out,validation(penalty),a.model,'09b' if penalty else '09')
    else:
        enqueue(a.out,ablation(),a.model,'08')
