"""Reuse the exact H3 drill and recorded H3 control group, with a separate H4 output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.interaction import FeedbackAim
from mc_rl.day_vision import DayVision
from mc_rl.prey_guard import GuardedPrey
from scripts import h3_handoff as drill

BASE = drill.OUT/'handoff'
DEST = drill.OUT/'handoff_h4_fixed'


class RecordedH4(FeedbackAim):
    def reset(self):
        super().reset()
        self.events = []

    def decide(self,pov,s):
        action = super().decide(pov,s)
        if self.feedback:
            self.events.append(dict(t=int(s['ticks']),events=self.feedback))
        return action


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    baseline=json.loads((BASE/'plan.json').read_text())
    assert (baseline['seeds'],baseline['search'],baseline['limit'])==(drill.SEEDS,drill.SEARCH,drill.LIMIT)
    assert not set(drill.SEEDS).intersection(drill.EVAL_SEEDS)
    files = {**baseline['files'],'scripts/h3_handoff.py':baseline['script']}
    for name,h in files.items():
        if digest(ROOT/name)!=h:
            raise RuntimeError('H3 source or weights changed: '+name)
    for f in ('mc_rl/interaction.py','scripts/h4_handoff.py','mc_rl/expert.py',
              'mc_rl/field_expert.py','mc_rl/task_env.py','mc_rl/privileged.py'):
        files[f]=digest(ROOT/f)
    controls = {str(s):digest(BASE/str(s)/'result.json') for s in drill.SEEDS}
    plan = dict(seeds=drill.SEEDS,search=drill.SEARCH,limit=drill.LIMIT,files=files,
                baseline=controls,version='H4',primary='inventory meat >= 1 after handover',
                attempts='first complete run per seed, no replay of valid failures')
    DEST.mkdir(exist_ok=True)
    path=DEST/'plan.json'
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(plan,indent=2))
        tmp.replace(path)
    if plan!=json.loads(path.read_text()):
        raise RuntimeError('Frozen H4 drill changed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('seeds',type=int,nargs='*')
    args=parser.parse_args()
    freeze()
    if args.freeze:
        return
    torch.set_num_threads(1)
    drill.require_java8()
    drill.ensure_display()
    agent=RecordedH4(DayVision(ROOT/'weights/trunk.torchscript'),
                     GuardedPrey(DayVision(ROOT/'weights/prey.torchscript')))
    env=drill.Approach(drill.make_world,action_repeat=8,pov_size=512)
    # The frozen runner's per-tick progress message says H3 for all agents.
    # The output directory and manifest identify this arm unambiguously.
    print('H4 via frozen H3 runner',flush=True)
    drill.DEST=DEST
    try:
        for seed in args.seeds or drill.SEEDS:
            if seed not in drill.SEEDS:
                parser.error('Seed outside frozen list')
            folder=DEST/str(seed)
            if (folder/'result.json').exists():
                continue
            agent.reset()
            drill.run(env,agent,seed)
            temp=folder/'feedback.tmp'
            temp.write_text(json.dumps(agent.events))
            temp.replace(folder/'feedback.json')
    finally:
        env.close()


if __name__=='__main__':
    main()
