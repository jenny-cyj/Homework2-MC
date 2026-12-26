"""Usage: python -m scripts.escape_course plan runs/name; ... worker runs/name --id 1"""
import argparse
import hashlib
import json
import os
import shutil
import time
import traceback
from pathlib import Path

import cv2
import torch

from scripts.escape_layouts import check_seed, layout, LANES, task_list
from scripts.escape_trial import dump, run
from scripts.navigation_course import cuboid, handlers, require_java8, ensure_display, SurviveDayWrapper
from scripts.start_malmo_client import delay_connection
from scripts.unified_course import Course
from survive_day.survive_specs import SeededWorldGenerator
from mc_rl.navigation_agent import build


class EscapeCourse(Course):
    lane='wood'
    spec=layout('flat',0,'dev')

    def create_server_world_generators(self):
        if self.spec.get('pose'):
            return [SeededWorldGenerator(str(self.spec['seed']))]
        return [handlers.FlatWorldGenerator(generatorString='1;7,62x3,2;1')]

    def create_agent_start(self):
        j=self.spec
        a=[handlers.AgentStartPlacement(*(j.get('pose') or [.5,64,.5,j['yaw'],0]))]
        if j['inventory']:
            a.append(handlers.SimpleInventoryAgentStart(j['inventory']))
        return a

    def create_server_decorators(self):
        if self.spec.get('pose'):
            return []
        xml=''.join(cuboid(*b) for b in self.spec['blocks'])
        return [handlers.DrawingDecorator(xml+self.spec.get('entities',''))]

    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=3000),
                handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(False)]


def enqueue(root,jobs,model=None,prefix='01'):
    for sub in ('queue','log','episodes','done'):
        (root/sub).mkdir(exist_ok=True,parents=True)
    for i,j in enumerate(jobs):
        check_seed(j['seed'])
        if j['task']=='E1' and not j.get('pose'):
            from scripts.escape_paths import witness
            path=witness(j)
            if bool(path)!=(j['lane']!='sealed'):
                raise ValueError('Walkability mismatch')
            j['walk_check']=path
        if j['arm'].startswith('ppo'):
            if not model or not model.is_file():
                raise ValueError('Supply the frozen actor')
            j['model']=str(model)
            j['sha256']=hashlib.sha256(model.read_bytes()).hexdigest()
        name=f"{prefix}_{i:04}_{j['group']}_{j['lane']}_{j['variant']}_{j['arm']}"
        dst=root/'queue'/(name+'.json')
        if dst.exists() or (root/'done'/dst.name).exists():
            raise FileExistsError(name)
        tmp=dst.with_suffix('.part')
        dump(tmp,j)
        tmp.rename(dst)


def version():
    files=[Path(__file__),Path('scripts/escape_trial.py'),Path('mc_rl/escape_walk.py'),
           Path('scripts/escape_layouts.py'),Path('mc_rl/escape_special.py'),Path('scripts/escape_special_score.py')]
    return hashlib.sha256(b''.join(p.read_bytes() for p in files if p.exists())).hexdigest()


def worker(root,idx,idle):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    stamp=version()
    base=build('U2',device='cpu')
    world=SurviveDayWrapper(EscapeCourse(841000,resolution=(512,512)).make(),
                            action_repeat=1,strip_reward=True)
    work=root/f'worker{idx}.job'
    if work.exists():
        raise FileExistsError(work)
    last=time.monotonic()
    try:
        while time.monotonic()-last<idle and not (root/'stop').exists():
            task=next(iter(sorted((root/'queue').glob('*.json'))),None)
            if task is None:
                time.sleep(1)
                continue
            if version()!=stamp:
                print('CODE CHANGE, restart worker',flush=True)
                break
            if shutil.disk_usage(root).free<1_000_000_000:
                raise OSError('insufficient free space')
            try:
                task.rename(work)
            except FileNotFoundError:
                continue
            j=json.loads(work.read_text())
            check_seed(j['seed'])
            if j.get('model') and hashlib.sha256(Path(j['model']).read_bytes()).hexdigest()!=j['sha256']:
                raise ValueError('Model changed after queueing')
            world.task.spec=j
            name=f"{j['lane']}_{j['variant']}_{j['arm']}"
            dest=root/'episodes'/j['group']/name
            print('START',time.strftime('%T'),name,flush=True)
            try:
                result=run(world,base,dest,j,stamp)
            except Exception:
                traceback.print_exc()
                work.rename(root/'log'/(task.stem+'.failed'))
                if not (dest/'result.json').exists() and dest.exists():
                    dest.rename(root/'log'/(task.stem+'.incomplete'))
                raise
            print('FINISH',time.strftime('%T'),name,*[result[k] for k in
                  ('outcome','trigger','ticks','min_hp','stalls','wall')],flush=True)
            work.rename(root/'done'/task.name)
            last=time.monotonic()
    finally:
        world.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['plan','worker'])
    p.add_argument('out',type=Path)
    p.add_argument('--id',type=int,default=1)
    p.add_argument('--idle',type=int,default=45)
    p.add_argument('--model',type=Path)
    p.add_argument('--revision',type=int,choices=(2,3,4),default=3)
    p.add_argument('--prefix',default='01')
    p.add_argument('--group',default='dev')
    p.add_argument('--lanes',nargs='+',choices=LANES,default=LANES)
    p.add_argument('--variants',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--arms',nargs='+',choices=['u2','rule','ppo','rule_forced','ppo_forced'],default=['u2','rule','ppo'])
    a=p.parse_args()
    if a.mode=='worker':
        worker(a.out,a.id,a.idle)
    else:
        enqueue(a.out,(dict(j,revision=a.revision) for j in task_list(a.group,a.arms,a.lanes,a.variants)),a.model,a.prefix)
