"""Rebuild the supplementary queues after dev/hold. Existing records are never overwritten."""
import argparse
from pathlib import Path

from scripts.escape_scenarios import scenarios, enqueue, shaft

CHECKS={
    'E2':('hold','stride','long113',2,['dead','low','slope'],['rule','ppo']),
    'E3':('dev','initial','long17',1,['edge','mixed','roof'],['ppo']),
    'E4':('hold','recheck','long59',2,['tower','column','lid','short','gap'],['rule','ppo']),
    'E5':('hold','recheck','long17',2,['spider','rear','hole'],['rule','ppo']),
}


def supplement(task):
    batch,group,run,rev,lanes,arms=CHECKS[task]
    name=task.lower()
    root=Path('runs',name+'_'+batch)
    actor=Path('runs',name+'_train',run,'best.torchscript')
    if not (root/'episodes').is_dir() or not actor.is_file():
        raise ValueError('First run dev and hold and provide original actor '+str(actor))
    tasks=[dict(j,group=group,arm=a,revision=rev) for j in scenarios(task,'dev')
           if j['lane'] in lanes for a in arms]
    if task=='E4':
        tasks.extend(dict(shaft('tower',1,'valid',task),group='fault',arm=a,revision=2,drop_first_place=1)
                     for a in ['u2','rule','ppo'])
    for j in tasks:
        if (root/'episodes'/j['group']/f"{j['lane']}_{j['variant']}_{j['arm']}").exists():
            raise FileExistsError('A supplementary trial is already present')
    enqueue(root,tasks,actor,'repro')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=CHECKS)
    supplement(p.parse_args().task)
