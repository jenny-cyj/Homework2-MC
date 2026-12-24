"""Controlled Minecraft scenes. The evaluator alone knows terrain, item and spawn coordinates."""
from time import perf_counter
import argparse
import json
from pathlib import Path
import sys

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.h5_course import Course, Marker, handlers, SurviveDayWrapper, AgentEnvView, save_frame, snapshot
from scripts.navigation_day import OUT, decision, freeze, ensure_display, build
from survive_day.survive_specs import require_java8
from mc_rl.navigation_agent import IntegratedAgent, RuleAgent, SidePathAim, TimedNavigation

ARMS = {'H5.1':SidePathAim, 'N1':RuleAgent, 'N1+B':IntegratedAgent}
PREY = dict(sheep='mutton',cow='beef',chicken='chicken',pig='porkchop')
LIMITS = dict(step=80,step_high=80,canopy_near=80,canopy=80,
              pickup=48,water=64,lava=64,wade=160,roam=80,wood=400,**{lane:400 for lane in PREY})
SEED=90410


def platform_ready(pov):
    # Sky and fog can have visible texture before the ground loads.
    r,g,b=pov[360:].astype('int16').transpose(2,0,1)
    return ((g>r+10)&(g>b+10)).mean()>.5


def cuboid(x,y,z,x2,y2,z2,kind):
    return (f'<DrawCuboid x1="{x}" y1="{y}" z1="{z}" x2="{x2}" '
            f'y2="{y2}" z2="{z2}" type="{kind}"/>')


class NavCourse(Course):
    def create_agent_start(self):
        if self.lane == 'wood':
            return [handlers.AgentStartPlacement(.5,64,.5,0,0)]
        if self.lane == 'wade':
            return [handlers.AgentStartPlacement(.5,62,.5,0,0),
                    handlers.SimpleInventoryAgentStart([
                        dict(type='wooden_sword',quantity=1),dict(type='wooden_pickaxe',quantity=1)])]
        return super().create_agent_start()

    def create_server_decorators(self):
        if self.lane.startswith(('step','canopy')):
            return super().create_server_decorators()
        xml = cuboid(-18,63,-18,18,63,18,'grass')
        if self.lane in ('roam','pickup'):
            xml += cuboid(-5,64,1,5,64,8,'grass')
            if self.lane=='pickup':
                xml += '<DrawItem x="0" y="65" z="2" type="beef"/>'
        elif self.lane in ('water','lava'):
            xml += cuboid(-4,63,2,4,63,6,self.lane)
        elif self.lane=='wade':
            xml += cuboid(-18,62,-18,18,62,18,'grass')
            # FlatWorld has air below the fixture, so sand would fall away.
            xml += cuboid(-7,61,-7,7,61,2,'stone')
            xml += cuboid(-7,62,-7,7,62,2,'water')
            xml += cuboid(-7,63,-7,7,63,2,'air')
            xml += cuboid(-18,63,3,18,63,18,'air')
        elif self.lane=='wood':
            xml += cuboid(0,64,4,0,69,4,'log')
        elif self.lane in PREY:
            animal=self.lane.capitalize()
            xml += f'<DrawEntity x="0.5" y="64" z="3.5" type="{animal}" yaw="90"/>'
        else:
            raise ValueError(self.lane)
        return [handlers.DrawingDecorator(xml)]


class Empty:
    def candidates(self,*args):
        return []


def trial(env, lane, version, folder, *, marker=False, controller=None):
    env.task.lane=lane
    obs=env.reset()
    for i in range(10):
        cmd=env.action_space.no_op()
        if lane!='wood':
            cmd['equip']='wooden_sword'
        obs,_,done,_=env.step(cmd)
        assert not done
    # MineRL may return only sky at the first reset while loading the arena.
    # Do not score wandering over the finish line without seeing the marker.
    warmup=10
    marker = marker or lane.startswith(('step','canopy'))
    if marker:
        while not Marker().candidates(obs['pov'],.16):
            if warmup>=50:
                raise RuntimeError(f'{lane}: missing marker at reset')
            obs,_,done,_=env.step(env.action_space.no_op())
            assert not done
            warmup+=1
    if lane in PREY:
        # Wait for the grass platform to render, without conditioning on the detector.
        while not platform_ready(obs['pov']):
            if warmup>=50:
                raise RuntimeError(f'{lane}: sky-only observation at reset')
            obs,_,done,_=env.step(env.action_space.no_op())
            assert not done
            warmup+=1
    s=snapshot(obs)
    assert not s['meat'] and abs(s['x']-.5)<.1 and abs(s['z']-.5)<.1
    if lane=='wade':
        assert abs(s['y']-62)<.02 and s['air']==300, (s['y'],s['air'])
    view=AgentEnvView(env)
    if controller is not None:
        agent=controller
    elif lane=='wood' or lane in PREY:
        agent=build(version)
    else:
        detector=Marker() if marker else Empty()
        agent=ARMS[version](None, detector)
    # Align the starting skill clock including H5.1. No terrain descriptors
    # or entity state are passed to the controller during the rollout.
    agent.reset()
    agent._env=view
    if lane!='wood':
        assert s['hand']=='wooden_sword'
        agent.hunting=True
        agent.stage='hunt'
        agent.scan_left=0
    if lane=='pickup':
        # Matched post-hit memory. A real dropped item, no active animal.
        agent.bearing=0.
        agent.lock=agent.serial=1
        agent.seen=(0,[.5,.5,.18,.22,.8],0.,0.,0.)
        agent.impact=(0,(.5,2.5))
        agent.pick_until=16
    folder.mkdir(exist_ok=True,parents=True)
    start=[s[k] for k in ('x','y','z','yaw','pitch','hand')]
    print('start',lane,version,start,flush=True)
    rows=[]
    passed=False
    low=s['life']
    air=s['air']
    min_y=s['y']
    profile = []
    started = perf_counter()
    for t in range(LIMITS[lane]):
        deciding=not agent.queue
        before=perf_counter()
        cmd=agent(obs,view)
        after=perf_counter()
        if deciding:
            assert agent.prev_state['ticks']==t
            save_frame(folder,t,obs)
            row=decision(agent,s,t)
            row.update(side=int(cmd['right'])-int(cmd['left']),jump=int(cmd['jump']),
                       forward=int(cmd['forward']),attack=int(cmd['attack']),target=agent.target)
            rows.append(row)
        sent=perf_counter()
        obs,_,done,info=env.step(cmd)
        if controller is not None:
            profile.append([(after-before)*1000,(perf_counter()-sent)*1000])
        s=snapshot(obs)
        low,air,min_y=min(low,s['life']),min(air,s['air']),min(min_y,s['y'])
        if lane in ('water','lava'):
            # Never credit an early stop, damage, entry into the pool or a fall.
            passed = t+1==LIMITS[lane] and low==20 and min_y>=63.95 and air==300
            if min_y<63.95 or low<20:
                break
        elif lane=='wade':
            passed=s['y']>=63 and s['z']>3.35 and s['air']==300 and abs(s['y']-63)<.02
        elif lane=='wood':
            passed=s['log']>0
        elif lane in PREY:
            passed=s[PREY[lane]]>0
        elif lane=='pickup':
            passed=s['meat']>0
        else:
            passed=s['z']>=2.4 and (lane.startswith('canopy') or s['y']>=65)
        if done or passed or agent.retired:
            break
    wall=perf_counter()-started
    save_frame(folder,t+1,obs)
    out=dict(version=version,lane=lane,warmup=warmup,elapsed=t+1,passed=bool(passed),min_life=low,
             min_air=air,min_y=min_y,meat=s['meat'],log=s['log'],start=start,
             end=[s[k] for k in ('x','y','z','yaw','pitch','hand')],phase=agent.phase)
    if lane in PREY:
        out.update(item=PREY[lane],quantity=s[PREY[lane]])
    print('end',out,flush=True)
    if controller is not None:
        out.update(profile=profile,wall=wall)
    tmp=folder/'result.tmp'
    tmp.write_text(json.dumps(dict(out,rows=rows),default=lambda a:a.item()))
    tmp.replace(folder/'result.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='course_v1')
    parser.add_argument('--only',choices=list(LIMITS),nargs='+')
    versions=parser.add_mutually_exclusive_group()
    versions.add_argument('--all-versions',action='store_true')
    versions.add_argument('--timing-only',action='store_true',help='test the corrected controller separately')
    args=parser.parse_args()
    if args.all_versions:
        ARMS['N1.1+B']=TimedNavigation
    if args.timing_only:
        ARMS = {'N1.1+B':TimedNavigation}
    dest=OUT/args.run
    lanes = {k:LIMITS[k] for k in args.only} if args.only else LIMITS
    freeze(dest,dict(versions=list(ARMS),lanes=lanes,seed=SEED),['navigation_course.py','h5_course.py'])
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    env=SurviveDayWrapper(NavCourse(SEED,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for lane in lanes:
            for arm in ARMS:
                folder=dest/f'{lane}_{arm}'
                if not (folder/'result.json').exists():
                    trial(env,lane,arm,folder)
    finally:
        env.close()
