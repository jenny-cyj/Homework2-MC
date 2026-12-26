"""Private course builders for the four independent specialists."""
import argparse
from pathlib import Path
import random

from scripts.escape_course import enqueue
from scripts.escape_layouts import check_seed
from scripts.escape_paths import witness


class Map:
    def __init__(self,seed):
        check_seed(seed)
        self.seed=seed
        self.rng=random.Random(seed)
        self.rot=self.rng.randrange(4)
        self.blocks=[]
        self.put(-26,53,-26,26,62,26,'dirt')
        self.put(-26,63,-26,26,63,26,'grass')

    def put(self,x,y,z,X,Y,Z,block):
        assert x<=X and y<=Y and z<=Z
        for _ in range(self.rot):
            x,z,X,Z=-Z,x,-z,X
        self.blocks.append([x,y,z,X,Y,Z,block])

    def job(self,task,lane,group,variant,kind,limit,**extra):
        return dict(task=task,lane=lane,group=group,variant=variant,kind=kind,limit=limit,
                    yaw=(90*self.rot+self.rng.choice([0,10,-10]))%360,seed=self.seed,rotation=self.rot,
                    blocks=self.blocks,pose=None,inventory=[],**extra)


CAVES=['slope','bend','low','lure','ledge','dead']


def cave(name,v,group):
    offset=dict(dev=0,valid=1,hold=2,fresh=3)[group]
    m=Map(851000+1000*offset+50*CAVES.index(name)+v)
    b=m.put
    d=5+offset+v%2
    b(-26,64,-26,26,65,26,'stone')
    if name=='bend':
        b(-1,64,-1,1,68,4,'air')
        b(1,64,2,d,68,4,'air')
        b(-2,66,-2,2,68,5,'stone')
        b(3,66,1,d-2,68,5,'stone')
        b(d,64,2,d,64,4,'stone')
    else:
        ceiling=66 if name=='low' else 67
        back=-d if name in ('dead','lure') else -2
        b(-1,64,back,1,68,d,'air')
        b(-2,ceiling,back-1,2,68,d-2,'stone')
        if name=='dead':
            b(-1,66,back-1,1,68,back+1,'air')
            b(-1,64,back,1,64,back,'stone')
            b(-1,66,d-1,1,68,d,'stone')
        else:
            b(-1,64,d,1,64,d,'stone')
        if name=='lure':
            # Daylight over a vertical two-high wall. No rise to use as a step.
            b(-1,66,back,1,68,back+2,'air')
            b(-1,66,1,1,66,d-2,'stone')
        if name=='ledge':
            b(2,56,d-1,4,68,d+6,'air')
    j=m.job('E2',name,group,v,'passage',260,surface=66,outside=d+.5)
    j['walk_check']=witness(j)
    if not j['walk_check']:
        raise ValueError(j)
    return j


DIG=['soil','pick','bare','mixed','roof','edge']
STACK=['tower','column','gap','lid','short','empty']
THREAT=['off','spider','rear','hole','low','sealed']


def shaft(name,v,group,task):
    choices=DIG if task=='E3' else STACK
    off=dict(dev=0,valid=1,hold=2,fresh=3)[group]
    m=Map((861000 if task=='E3' else 871000)+1000*off+50*choices.index(name)+v)
    b=m.put
    if off==2:
        m.rot=(m.rot+1)%4
    gap=name=='gap'
    high=3 if name in ('column','short') else 2
    if gap:
        b(-7,58,1,7,63,1,'air')
        b(-7,64,-3,-1,66,0,'stone')
        b(1,64,-3,7,66,0,'stone')
        b(0,64,-3,0,66,-1,'stone')
    else:
        b(-14,64,-14,14,63+high,14,'dirt' if name=='soil' else 'stone')
        b(0,64,0,0,65+high,0,'air')
        if name in ('roof','mixed'):
            b(1,65,0,1,65,0,'dirt')
        if name=='roof':
            b(-1,66,-1,0,66,-1,'stone')
            b(-1,66,0,-1,66,1,'stone')
            b(0,66,1,0,66,1,'stone')
        if name=='edge':
            b(2,56,-2,4,67,2,'air')
            b(0,65,1,0,65,1,'dirt')
        if name=='lid':
            b(0,66,0,0,66,0,'stone')
    if off and not gap:
        # Changed rim and rear wall. Same spawn orientation alone is not an independent geometry.
        if name not in ('roof','lid'):
            b(-1,64,-2,1,65+high,-1,'stone')
            b(-2,64,0,-1,64+high,0,'stone')
        elif name=='roof':
            b(1,64,1,2,67,2,'stone')
        else:
            b(-1,66,-1,1,66,1,'stone')
        if name=='mixed':
            b(1,65,0,1,65,0,'stone')
            b(0,65,1,0,65,1,'dirt')
        if name=='edge':
            b(-2,53,2,2,62,3,'stone')
        if task=='E4':
            b(2,64,0,3,63+high,1,'dirt')
    if off and gap:
        b(-6,64,2,-2,65,4,'stone')
        b(-6,64,5,4,67,5,'stone')
    kind='negative' if name in ('lid','short','empty') else 'shaft' if not gap else 'gap'
    j=m.job(task,name,group,v,kind,300 if task=='E3' else 180,
            surface=64 if gap else 64+high,outside=2.4 if gap else 1.35)
    if name=='pick':
        j['inventory']=[dict(type='wooden_pickaxe',quantity=1)]
    if task=='E4' and name!='empty':
        j['inventory']=[dict(type='cobblestone' if name=='column' else 'dirt',quantity=1 if name=='short' else (3 if off else 5))]
    if task=='E3':
        assert not witness(j)
    return j


def threat(name,v,group):
    off=dict(dev=0,valid=1,hold=2,fresh=3,pilot=4)[group]
    m=Map(881000+1000*off+50*THREAT.index(name)+v)
    b=m.put
    # A dark, roofed hollow. Monsters are placed explicitly; global spawning is disabled.
    b(-10,64,-10,10,68,10,'stone')
    width=5 if group=='pilot' else (8 if group=='dev' else 9)
    b(-2,64,-width,2,65 if name=='low' else 66,width,'air')
    if name!='sealed':
        b(-1,64,width+1,1,68,11,'air')
    if name=='hole':
        b(0,67,-1,1,68,0,'air')
    j=m.job('E5',name,group,v,'negative' if name=='off' else 'attack',180,
            surface=64,outside=width+1)
    if name!='off':
        x,z=0,width-1 if name=='rear' else 1-width
        for _ in range(m.rot):
            x,z=-z,x
        j['entities']=f'<DrawEntity x="{x+.5}" y="64" z="{z+.5}" type="Spider" yaw="90"/>'
    return j




def scenarios(task,group):
    if task in ('E3','E4'):
        return [shaft(k,0,group,task) for k in (DIG if task=='E3' else STACK)]
    if task=='E5':
        return [threat(k,0,group) for k in THREAT]
    if task=='E2':
        return [cave(k,0,group)for k in CAVES]
    raise ValueError(task)


def plan(out,task,group,arms,model,prefix,lanes=None,revision=1):
    jobs=[]
    for spec in scenarios(task,group):
        if lanes and spec['lane'] not in lanes:
            continue
        jobs.extend(dict(spec,arm=arm,revision=revision)for arm in arms)
    if not jobs:
        raise ValueError('Empty plan')
    enqueue(out,jobs,model,prefix)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('task')
    p.add_argument('group')
    p.add_argument('--arms',nargs='+',default=['u2','rule','ppo'])
    p.add_argument('--model',type=Path)
    p.add_argument('--lanes',nargs='+')
    p.add_argument('--prefix',default='01')
    p.add_argument('--revision',type=int,default=1)
    a=p.parse_args()
    plan(a.out,a.task,a.group,a.arms,a.model,a.prefix,a.lanes,a.revision)
