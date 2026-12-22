"""Replay H5.1 handovers up to each policy's first different emitted command."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_h4_history import restore, MockSurviveEnv, AgentEnvView, DayVision, GuardedPrey, torch
from scripts.navigation_day import OUT
from scripts.navigation_course import ARMS
from mc_rl.navigation_agent import TimedNavigation

POLICIES = dict(ARMS, **{'N1.1+B':TimedNavigation})

HISTORY=OUT.parent/'aim/handoff_h51_new'


class SharedBoxes:
    """All policies see the same frame until a divergence, cache only within a frame."""
    def __init__(self):
        self.detector=GuardedPrey(DayVision(ROOT/'weights/prey.torchscript'))
        self.boxes={}

    def candidates(self,pov,threshold):
        if threshold not in self.boxes:
            self.boxes[threshold]=self.detector.candidates(pov,threshold)
        return self.boxes[threshold]


def compare(folder,data,detector):
    env=MockSurviveEnv(action_repeat=1,privileged=False)
    try:
        obs=env.reset()
        view=AgentEnvView(env)
        policies={v:cls(None,detector) for v,cls in POLICIES.items()}
        diff={}
        for row in data['rows']:
            detector.boxes.clear()
            restore(obs,folder,row)
            actions={}
            for name, agent in policies.items():
                if name in diff:
                    continue
                assert agent.mem.ticks==row['t']
                seq=[agent(obs,view)]
                while agent.queue:
                    seq.append(agent(obs,view))
                cmd=seq[0]
                actions[name]=np.array([[c['forward'], c['back'], c['left'], c['right'],
                                         c['jump'],c['attack'],*c['camera']] for c in seq])
                if name=='H5.1':
                    assert (agent.pending==row['macro'] and len(seq)==row['planned']
                            and bool(cmd['forward'])==row['forward'] and bool(cmd['jump'])==row['jump']
                            and int(cmd['right'])-int(cmd['left'])==row['side']
                            and np.allclose(cmd['camera'],row['camera'])), (folder,row['t'])
                elif len(seq)!=row['planned'] or not np.allclose(actions[name],actions['H5.1']):
                    diff[name]=dict(t=row['t'],old=row['macro'],new=agent.pending,
                                    old_phase=row['phase'],new_phase=agent.phase,
                                    reason=(agent.nav_log.get('event') or agent.probe_log.get('reason')
                                            if name.endswith('+B') else None) or
                                            (agent.stride.reason if agent.stride else 'aim'))
        for v in ('N1','N1+B','N1.1+B'):
            yield dict(seed=data['seed'],version=v,old_meat=data['meat'],
                       **diff.get(v,dict(t=None,old=None,new=None,old_phase=None,new_phase=None,reason=None)))
    finally:
        env.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    detector=SharedBoxes()
    rows=[]
    for folder in sorted(HISTORY.glob('*/result.json')):
        data=json.loads(folder.read_text())
        if data['contact']:
            rows.extend(compare(folder.parent,data,detector))
            print(data['seed'],*(r['t'] for r in rows[-3:]),flush=True)
    if not rows:
        sys.exit('Missing H5.1 handover results: '+str(HISTORY))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'history_timing.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
