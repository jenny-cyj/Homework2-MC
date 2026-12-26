"""E5 follow-up. New, offset exit geometry with frozen 13-tick actors."""
from pathlib import Path
from scripts.escape_scenarios import Map, enqueue


def jobs():
    for i,delta in enumerate([-1,1]):
        m=Map(884710+i)
        m.put(-10,64,-10,10,68,10,'stone')
        m.put(-2,64,-9,2,66-i,9,'air')
        m.put(delta-1,64,10,delta+1,68,12,'air')
        x,z=0,-8
        for _ in range(m.rot):
            x,z=-z,x
        name=['left','right'][i]
        entity=f'<DrawEntity x="{x+.5}" y="64" z="{z+.5}" type="Spider" yaw="90"/>'
        j=m.job('E5',name,'hold',0,'offset',180,surface=64,outside=10,entities=entity)
        # Alternate ordering to avoid aligning every treatment with the first reset.
        for rev in ((1,3) if i==0 else (3,1)):
            kind='plain' if rev==1 else 'align'
            for arm in ['u2','rule','ppo']:
                yield dict(j,lane=name+'_'+kind,kind=kind,revision=rev,arm=arm)


if __name__=='__main__':
    enqueue(Path('runs/e5_shift'),jobs(),Path('runs/e5_train/long17/best.torchscript'),'01')
