"""Check H5.1 against each real H5 recording until an action differs."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_h4_history import (DayVision, GuardedPrey, MockSurviveEnv, AgentEnvView,
                                      OUT, restore, write_csv, torch)
from mc_rl.side_path import SidePathAim


def check(data,path,detector):
    base=MockSurviveEnv(action_repeat=1,privileged=False)
    try:
        obs=base.reset()
        view=AgentEnvView(base)
        agent=SidePathAim(None,detector)
        rows=data['rows']
        first=None
        for i,r in enumerate(rows):
            restore(obs,path,r)
            assert agent.mem.ticks==r['t']
            cmd=agent(obs,view)
            if (agent.pending!=r['macro'] or agent.phase!=r['phase'] or agent.lock!=r['lock']
                    or len(agent.queue)+1!=r['planned'] or bool(cmd['forward'])!=r['forward']
                    or bool(cmd['jump'])!=r['jump'] or int(cmd['right'])-int(cmd['left'])!=r['side']
                    or not np.allclose(cmd['camera'],r['camera'])):
                first=r['t']
                break
            while agent.queue:
                agent(obs,view)
        return dict(seed=data['seed'],decisions=len(rows),matched=i if first is not None else len(rows),
                    first_different_tick=first)
    finally:
        base.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    detector=GuardedPrey(DayVision(ROOT/'weights/prey.torchscript'))
    results=[]
    for path in sorted((OUT/'handoff_h5').glob('*/result.json')):
        data=json.loads(path.read_text())
        if data['contact']:
            results.append(check(data,path.parent,detector))
            print(results[-1],flush=True)
    write_csv('h5_side_replay',results)
