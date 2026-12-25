"""Fixed guard policy, 2 x 2 detector ablation. Run in a frozen project copy."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from survive_day.constants import EVAL_SEEDS

ARMS = {'A': (True, True), 'B': (False, True), 'C': (True, False), 'D': (False, False)}
DETECTORS = ('trunk', 'prey')


def save(path, data):
    tmp = path.with_suffix('.%s.tmp' % os.getpid())
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=lambda a:a.item())+'\n')
    tmp.replace(path)


def freeze(out):
    paths = [ROOT/'submission.py',Path(__file__).resolve(),*ROOT.glob('mc_rl/*.py'),
             *ROOT.glob('survive_day/*.py'),*(ROOT/'weights'/f'{k}.torchscript' for k in DETECTORS)]
    data = dict(arms={k:list(v) for k,v in ARMS.items()},seeds=list(EVAL_SEEDS),
                resolution=512,action_repeat=1,controller='guard',
                files={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths})
    out.mkdir(parents=True,exist_ok=True)
    with (out/'plan.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=out/'plan.json'
        if not path.exists():
            save(path,data)
        if json.loads(path.read_text())!=data:
            raise RuntimeError('Frozen source, weights or settings changed')


class Detector:
    """Empty candidates when disabled. Count actual calls separately from requests."""
    def __init__(self, backend=None):
        self.backend=backend
        self.requests=self.inferences=0

    def candidates(self, pov, threshold=.25):
        self.requests+=1
        if self.backend is None:
            return []
        self.inferences+=1
        return self.backend.candidates(pov,threshold)


def build(arm):
    import torch
    from mc_rl.day_guard import GuardedDayController
    from mc_rl.day_vision import DayVision
    from mc_rl.prey_guard import GuardedPrey
    torch.set_num_threads(1)
    if arm=='A':
        from submission import agent
        agent.vision=Detector(agent.vision)
        agent.prey.detector=Detector(agent.prey.detector)
        return agent
    tree,prey=[Detector(DayVision(ROOT/'weights'/f'{name}.torchscript') if active else None)
               for name,active in zip(DETECTORS,ARMS[arm])]
    return GuardedDayController(tree,GuardedPrey(prey))


class Audit:
    """Observe public information without modifying actions or supplying a seed to the policy."""
    def __init__(self, agent, folder):
        self.agent=agent
        self.pov_size=agent.pov_size
        self.folder=folder
        self.t=0
        self.first={}
        self.max_meat=0
        self.counts=Counter()
        self.min_life=20
        self.last_stage=None
        self.last_state=None
        self.prev_action=None
        self.origin=None

    def counters(self):
        return {k:dict(requests=d.requests,inferences=d.inferences)
                for k,d in zip(DETECTORS,(self.agent.vision,self.agent.prey.detector))}

    def __call__(self,obs,env):
        a=self.agent
        deciding=env is not a._env or not a.queue
        cmd=a(obs,env)
        if deciding:
            s=a.prev_state
            if self.t==0:
                self.origin=[s[k] for k in ('x','y','z','yaw','pitch')]
                assert env.action_repeat==1 and obs['pov'].shape==(512,512,3)
            assert s['ticks']==self.t
            self.counts[a.stage]+=1
            self.min_life=min(s['life'],self.min_life)
            self.max_meat=max(s['meat'],self.max_meat)
            ate=self.prev_action=='eat' and (s['food']>self.last_state['food'] or
                                            s['meat']<self.last_state['meat'])
            before=len(self.first)
            for k,seen in [('log',s['log']),('table',s['crafting_table']),
                           ('tools',s['wooden_sword'] and s['wooden_pickaxe']),
                           ('hunt',a.stage=='hunt'),('attack',a.stage=='hunt' and a.pending=='attack'),
                           ('meat',s['meat']),('ate',ate),('inside',a.stage=='inside')]:
                if seen:
                    self.first.setdefault(k,self.t)
            frame=before!=len(self.first) or a.stage!=self.last_stage
            if frame:
                from PIL import Image
                Image.fromarray(obs['pov']).save(self.folder/f'{self.t}.png',compress_level=1)
            self.log.write(json.dumps(dict(t=self.t,stage=a.stage,phase=a.phase,macro=a.pending,
                    frame=frame,**{k:s[k] for k in ('life','food','air','log','meat','x','y','z')}),
                    default=lambda v:v.item())+'\n')
            self.last_state=s
            self.last_stage=a.stage
            self.prev_action=a.pending
        if self.t%500==0 or (deciding and frame):
            save(self.folder/'progress.json',dict(t=self.t,stage=a.stage,first=self.first,
                                                 calls=self.counters(),life=self.last_state['life']))
            self.log.flush()
        self.t+=1
        return cmd


def run(arm,seed,folder):
    from mc_rl.display import ensure_display
    from survive_day.eval import evaluate
    ensure_display()
    start=time.monotonic()
    agent=build(arm)
    attempt=folder/f'try_{time.time_ns()}'
    attempt.mkdir()
    print('start',arm,seed,attempt,flush=True)
    observer=Audit(agent,attempt)
    with (attempt/'decisions.jsonl').open('x') as observer.log:
        result=evaluate(observer,seeds=(seed,),action_repeat=1)
    calls=observer.counters()
    assert observer.t==result['episodes'][0]['survival_steps']
    for name,active in zip(DETECTORS,ARMS[arm]):
        assert calls[name]['inferences']==(calls[name]['requests'] if active else 0)
    report=dict(arm=arm,seed=seed,report=result,attempt=attempt.name,calls=calls,
                first=observer.first,decisions=observer.counts,spawn=observer.origin,
                max_meat=observer.max_meat,min_life=observer.min_life,reason=agent.risk_reason,
                seconds=round(time.monotonic()-start,1))
    save(folder/'result.json',report)
    print('done',report,flush=True)


def next_job(out):
    # Rotate first position between arms and take one process per episode.
    for i,seed in enumerate(EVAL_SEEDS):
        for j in range(4):
            arm='ABCD'[(i+j)%4]
            folder=out/arm/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            with (folder/'lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (folder/'result.json').exists():
                    continue
                if len(list(folder.glob('try_*')))>=3:
                    continue
                run(arm,seed,folder)
                return True
    return False


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    freeze(args.out)
    if not next_job(args.out):
        sys.exit(42)
