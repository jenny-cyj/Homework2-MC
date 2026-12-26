"""Replay capture and scoring, never called by the actor."""
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mc_rl.features import snapshot
from mc_rl.target_metrics import TargetMetrics
from survive_day.eval import AgentEnvView

KEYS='forward back left right sprint sneak jump attack use'.split()
FIELDS='x y z yaw pitch life air food sky sky_light light hand dirt cobblestone wooden_pickaxe wooden_sword log'.split()


def dump(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,default=lambda x:x.item(),separators=(',',':')))


def sample(obs):
    s=snapshot(obs)
    return {k:s.get(k,0) for k in FIELDS}


class WalkScore:
    def __init__(self,spec,start):
        self.spec=spec
        self.start=start
        self.count=self.relapse=0
        self.exit=self.stable=None
        self.outside=False

    def step(self,t,s,stalled):
        g=self.spec
        if g.get('pose'):
            # Natural sites use a pre-registered polygon or clearance radius, not U2's status.
            out=(s['y']>=g['surface']-.02 and
                 math.hypot(s['x']-self.start['x'],s['z']-self.start['z'])>=g['outside'])
        elif g['lane'] in ('pit','trench','sealed'):
            out=s['y']>=65.98
        else:
            out=max(abs(s['x']-.5),abs(s['z']-.5))>=g['outside'] and s['y']>=63.98
        on_ground=abs(round(s['y'])-s['y'])<.005
        if not out and self.outside:
            self.relapse+=1
            self.outside=False
        if out and on_ground:
            self.outside=True
            if self.exit is None:
                self.exit=t
        ok=self.outside and s['air']==300 and s['life']>=self.start['life'] and not stalled
        self.count=self.count+1 if ok else 0
        if self.count>=20 and self.stable is None:
            self.stable=t
        return self.stable is not None

    def extra(self):
        return dict(first_exit=self.exit,stable=self.stable,relapses=self.relapse)


def make_agent(base,job):
    if job['arm']=='u2':
        return base
    if job['task']=='E1':
        from mc_rl.escape_walk import EscapeWalk
        return EscapeWalk(base,job.get('model'),forced=job['arm'].endswith('_forced'),
                          duration=job.get('duration',9), revision=job.get('revision',3))
    from mc_rl.escape_special import Special
    return Special(base,job['task'],job.get('model'),forced=job["arm"].endswith("_forced"),revision=job.get("revision",1))


def rendered(pov):
    ground=pov[308:470].astype(float)
    texture=np.abs(np.diff(ground,axis=1)).mean()
    if texture>=.19:
        return True
    # An unlit enclosure can have very little absolute contrast.
    # Require texture across the wall, not just the crosshair or a HUD edge.
    strips=pov[116:456:1,64:448].astype(float)
    return bool(.045<=texture and strips.mean()<20 and strips.std()>1.2
                and min(abs(np.diff(region,axis=1)).mean()
                        for region in np.split(strips,4,axis=1))>.025)


def run(world,base,dest,job,version):
    began=time.monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    dump(dest/'spec.json',job)
    obs=world.reset()
    time.sleep(.45)  # Allow chunk upload on software rendering before warm-up.
    # Fixed pre-roll across arms. Do not begin before the world has rendered.
    warm=(12 if job['group']=='hold' else 4) if job['task']=='E5' else 36
    for _ in range(warm):
        obs,_,done,_=world.step(world.action_space.no_op())
        if done:
            raise RuntimeError('mission ended at reset')
    extra=0
    while not rendered(obs['pov']) and extra<144:
        if extra%12==0:
            time.sleep(.28)
        obs,_,done,_=world.step(world.action_space.no_op())
        if done:
            raise RuntimeError('mission ended while awaiting a rendered frame')
        extra+=1
    start=sample(obs)
    dump(dest/'spawn.json',dict(start=start,warm=warm+extra))
    Image.fromarray(obs['pov']).save(dest/'start.png')
    ground=float(np.abs(np.diff(obs['pov'][308:470].astype(float),axis=1)).mean())
    if not rendered(obs['pov']) or start['air']!=300 or start['life']!=20:
        raise RuntimeError(('initial state',start,ground))
    if not job.get('pose') and math.dist((start['x'],start['y'],start['z']),(.5,64,.5))>.08:
        raise RuntimeError(('invalid spawn',start))
    view=AgentEnvView(world)
    base.reset()
    base._env=view
    actor=make_agent(base,job)
    judge=WalkScore(job,start)
    if job['task']!='E1':
        from scripts.escape_special_score import Judge
        judge=Judge(job,start)
    audit=TargetMetrics()
    rows=[]
    hp,air=20,300
    back=turn=bad=move=blocked=0
    prev=None
    decision_count=0
    success=False
    drops=job.get('drop_first_place',0)
    if drops:
        assert job['task']=='E4' and job['group']=='fault' and drops==1
    q=start
    with (dest/'trace.jsonl').open('x') as out:
        for t in range(job['limit']):
            s=q
            if t%2==0:
                cv2.imwrite(str(dest/f'{t}.jpg'),obs['pov'][:,:,::-1],[1,89])
            cmd=actor(obs,view)
            nav=dict(getattr(actor,'trace',{})) if actor is not base else {}
            if not nav.get('active'):
                nav.update(stage=base.stage,base_phase=base.phase,pending=base.pending)
            # Harness-only resilience test. Simulate an unexecuted request.
            # The trace distinguishes requested vs. transmitted commands.
            if drops and cmd.get('place','none')!='none':
                drops-=1
                nav['dropped_place']=str(cmd['place'])
                cmd=dict(cmd,place='none')
            keys=[k for k in KEYS if cmd.get(k)]
            camera=list(map(float,cmd['camera']))
            if nav.get('decision'):
                decision_count+=int(job['arm'].startswith('ppo') and nav.get('executed') is not None)
                if nav.get('executed') is not None:
                    action=nav['executed']
                    if job['task'] in ('E1','E2') and prev is not None and (action-prev)%4==2:
                        back+=1
                    prev=action
            turn+=abs(camera[1])
            blocked+=int(nav.get('veto',False))
            obs,_,done,_=world.step(cmd)
            q=sample(obs)
            audit.step(s,q,cmd)
            if any(k in keys for k in KEYS[:4]):
                move+=1
                bad+=math.hypot(q['x']-s['x'],q['z']-s['z'])<.03
            hp=min(hp,q['life'])
            air=min(air,q['air'])
            row=dict(s,t=t,keys=keys,camera=camera,nav=nav,stalled=audit.stalled,
                     place=str(cmd.get('place','none')),equip=str(cmd.get('equip','none')))
            rows.append(row)
            out.write(json.dumps(row,default=lambda x:x.item())+'\n')
            if t%16==0:
                out.flush()
            if job['task']!='E1':
                judge.observe(row,q,obs['pov'])
            success=judge.step(t+1,q,audit.stalled)
            if done or hp<=0 or success:
                break
    ticks=len(rows)
    cv2.imwrite(str(dest/f'{ticks}.jpg'),obs['pov'][:,:,::-1],[1,92])
    Image.fromarray(obs['pov']).save(dest/'end.png')
    trigger=getattr(actor,'trigger',None)
    outcome='death' if hp<=0 else ('stable' if success else ('ended' if done else 'timeout'))
    result={k:job[k] for k in ('task','lane','group','variant','seed','kind','arm','limit')}
    result.update(revision=job.get("revision"), repeated_block=sum(r["nav"].get("repeated_block",False) for r in rows),extra_warm=extra,outcome=outcome,start=start,end=q,first_texture=ground,version=version,
                  model_sha256=hashlib.sha256(Path(job['model']).read_bytes()).hexdigest() if job.get('model') else None,
                  ticks=ticks,cost=ticks if success else job['limit'],alive=hp>0,min_hp=hp,min_air=air,
                  stalls=audit.summary()['stuck_events'],motion=move,ineffective=bad,invalid_ratio=bad/max(move,1),
                  turn=round(turn,2),reverse=back,blocked=blocked,trigger=trigger,release=getattr(actor,'release',None),
                  takeover_ticks=getattr(actor,'active_ticks',0),decisions=decision_count,
                  wall=round(time.monotonic()-began,2),**judge.extra())
    dump(dest/'result.json',result)
    return result
