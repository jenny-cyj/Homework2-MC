"""A separate, post-release E1 transfer check. Do not change the original holdout."""
import argparse
from pathlib import Path

from scripts.escape_course import enqueue
from scripts.escape_layouts import check_seed

# Source trajectories were collected in W3 before designing this guard.
# The first two are known cases. Use the actual y of the original leaf shelf spawn.
BANKS=[
    ('bank_dev','leaf_shelf',7342195,[-122.5,69,233.5,240,0],71,'water_05_u2/68-233'),
    ('bank_dev','sand_steps',68043519,[202.5,64,-194.5,30,0],66,'water_12_u2/232-355'),
    ('bank_new','river_bend',31850649,[184.5,63,-30.5,292.5,0],64,'water_01_u2/278-387'),
    ('bank_new','narrow_bank',90513642,[79.5,63,213.5,255,0],64,'water_04_u2/168-262'),
]


def jobs():
    for group,name,seed,pose,height,source in BANKS:
        check_seed(seed)
        for arm in ['u2','rule','ppo']:
            yield dict(task='E1',lane=name,seed=seed,variant=0,group=group,kind='natural',
                       pose=pose,inventory=[],surface=height,outside=4.5,limit=240,
                       prior=source,revision=5,arm=arm)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--model',type=Path,default=Path('runs/e1_train/long113/best.torchscript'))
    p.add_argument('--guard',action='store_true')
    args=p.parse_args()
    if args.guard:
        trials=(dict(j,revision=6,group='bank_guard')for j in jobs()if j['group']=='bank_dev')
        enqueue(args.root,trials,args.model,'02')
    else:
        enqueue(args.root,jobs(),args.model,'01')
