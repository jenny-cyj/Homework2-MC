"""Feed archived *exit events* only into the N1.1+B stop test. No rollout claims."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.day_navigation import Step
from mc_rl.navigation_agent import TimedNavigation


def first_cycle(rows):
    agent = TimedNavigation(None,None)
    agent.reset()
    for row in rows:
        if row['phase']!='route_end':
            continue
        agent.stage = row['stage']
        agent.rescue = dict(reason=row['nav']['reason'])
        p = Step.here(dict(row,ticks=row['t']))
        p.swimming = row['nav']['mode']=='water'
        agent._release(p,row['nav']['event']=='exit')
        if agent.risk_reason=='route_cycle':
            return [int(q.t) for q in agent.dry_exits]
    return []


if __name__=='__main__':
    for folder in sorted((ROOT/'runs/route4/nav/day_v1').glob('N1+B_*')):
        with (folder/'decisions.jsonl').open() as f:
            print(folder.name,first_cycle(map(json.loads,f)))
