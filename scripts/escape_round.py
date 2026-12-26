"""Development ablations. Reuse only exact U2 matches, with explicit provenance."""
import argparse
import json
from pathlib import Path

from scripts.escape_course import enqueue
from scripts.escape_layouts import task_list, LANES


def dev(out, previous, model, full=False, revision=3):
    if full:
        jobs=task_list('dev',['rule','ppo'],LANES)
        prefix='05'
    else:
        jobs=task_list('dev',['ppo','rule'],['pit','trench'],[0])
        jobs=list(jobs)+list(task_list('dev',['ppo_forced','rule_forced'],['pit'],[0]))
        prefix='01'
    result=[]
    for j in jobs:
        j['revision']=revision
        if full and j['variant']==0 and j['lane'] in ['pit','trench']:
            continue
        p=previous/'episodes'/'dev'/f"{j['lane']}_{j['variant']}_u2"
        raw=json.loads((p/'spec.json').read_text())
        assert all(v==raw[k] for k,v in j.items() if k not in ['revision','arm'])
        folder=out/'episodes'/'dev'
        folder.mkdir(parents=True,exist_ok=True)
        # A symbolic reference avoids presenting a repeated U2 replay as a new trial.
        link=folder/p.name
        if not link.exists():
            link.symlink_to(p.resolve(),target_is_directory=True)
        result.append(j)
    enqueue(out,result,model,prefix)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('previous',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('revision',type=int)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    dev(a.out,a.previous,a.model,a.full,a.revision)
