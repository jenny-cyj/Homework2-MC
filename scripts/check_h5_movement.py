"""Playback of real slope and low-canopy frames up to the first differing action."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_h4_history import (DayVision,GuardedPrey,MockSurviveEnv,AgentEnvView,
                                      OUT,restore,write_csv,torch)
from mc_rl.focus import FocusedAim
from mc_rl.interaction import FeedbackAim


def check(folder,seed,start,end,detector):
    path=OUT/folder/str(seed)
    rows=json.loads((path/'result.json').read_text())['rows']
    base=MockSurviveEnv(action_repeat=1,privileged=False)
    try:
        obs=base.reset()
        view=AgentEnvView(base)
        old,new=FeedbackAim(None,detector),FocusedAim(None,detector)
        for r in rows:
            if not start<=r['t']<=end:
                continue
            restore(obs,path,r)
            cmds=[]
            for a in (old,new):
                assert a.mem.ticks==r['t']-start
                cmd=a(obs,view)
                cmds.append((a.pending,bool(cmd['jump']),int(cmd['right'])-int(cmd['left']),
                             cmd['camera'].tolist(),len(a.queue)+1))
                while a.queue:
                    a(obs,view)
            assert (old.pending,old.phase)==(r['macro'],r['phase']),(r["t"],old.phase,old.pending,new.phase,new.pending,new.feedback)
            if cmds[0]!=cmds[1]:
                return dict(folder=folder,seed=seed,start=start,tick=r['t'],old=old.pending,
                            new=new.pending,side=cmds[1][2],events='|'.join(new.feedback))
        raise AssertionError(f'No change in {seed}')
    finally:
        base.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    detector=GuardedPrey(DayVision(ROOT/'weights/prey.torchscript'))
    probes=[check('handoff_h4_fixed',1041,188,230,detector),
            check('handoff_h4',193804,282,314,detector)]
    print(*probes,sep='\n')
    write_csv('h5_movement',probes)
