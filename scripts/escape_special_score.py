"""Independent scoring. All knowledge of targets remains here and in the scene builder."""
from math import atan2, degrees, floor, hypot

import numpy as np

from scripts.escape_trial import WalkScore


def facing_exit(job,s,rgb):
    # Projected direction and geometric visibility of the last ascending step,
    # plus sky-coloured support in that part of the RGB image.
    x,_,z=job['walk_check'][-1]
    dx,dz=x+.5-s['x'],z+.5-s['z']
    az=(degrees(atan2(-dx,dz))-s['yaw']+180)%360-180
    if abs(az)>59 or abs(s['pitch'])>46:
        return False
    eye=s['y']+1.62
    n=int(max(2,hypot(dx,dz)*5))
    for k in range(1,n):
        w=k/n
        a,b,c=floor(s['x']+dx*w),floor(eye+(job['surface']+.55-eye)*w),floor(s['z']+dz*w)
        solid=next((v!='air' for i,j,l,m,h,r,v in reversed(job['blocks'])
                    if i<=a<=m and j<=b<=h and l<=c<=r),False)
        if solid:
            return False
    u=int(256+119*np.tan(np.deg2rad(az)))
    r,g,b=rgb[40:344:3,max(0,u-32):u+32:2].astype(np.int16).transpose(2,0,1)
    return bool(((b>r+23)&(b>g+12)&(g>125)).sum()>=6)


class CaveJudge(WalkScore):
    def __init__(self,job,start):
        super().__init__(job,start)
        self.seen=None

    def observe(self,row,q,rgb):
        if self.seen is None and facing_exit(self.spec,q,rgb):
            self.seen=row['t']+1

    def step(self,t,q,stalled):
        # Require the surface height and horizontal clearance, as in the natural walk judge.
        old=self.spec
        self.spec=dict(old,pose=True)
        try:
            return super().step(t,q,stalled)
        finally:
            self.spec=old

    def extra(self):
        return dict(super().extra(),first_view=self.seen,
                    after_view=None if self.seen is None or self.stable is None else self.stable-self.seen)


class ToolJudge(WalkScore):
    def __init__(self,job,start):
        super().__init__(dict(job,pose=True),start)
        self.dig=self.place=self.spent=self.fall=self.bad=self.idle=0
        self.retreat=0
        self.ready=self.last=None
        self.first_hit=self.recovered=None
        self.hits=self.calm=self.missing=0
        self.lowest=start['life']

    def observe(self,row,q,rgb):
        self.last=q
        if 'attack' in row['keys']:
            self.dig+=1
            self.bad+=int(row['pitch']>=65)
            if not self.idle:
                self.idle=1
        self.retreat+=int('back'in row['keys'])
        if row['nav'].get('breach') and self.ready is None:
            self.ready=row['t']
            self.idle=0
        self.place+=int(row['place']!='none')
        for k in ['dirt','cobblestone']:
            self.spent+=max(0,row[k]-q[k])
        self.fall+=int(q['y']<self.start['y']-.5<=row['y'])
        if row['life']>q['life']:
            self.hits+=1
            self.calm=0
            if self.first_hit is None:
                self.first_hit=row['t']+1
        else:
            self.calm+=1
        self.lowest=min(self.lowest,q['life'])
        if self.first_hit is not None and self.calm>=30 and self.recovered is None:
            self.recovered=row['t']+1

    def step(self,t,q,stalled):
        if self.spec['task']=='E5':
            return self.attack_step(t,q,stalled)
        return super().step(t,q,stalled)

    def attack_step(self,t,q,stalled):
        safe=(q['life']>0 and q['air']==300 and self.calm>=30 and not stalled)
        out=hypot(q['x']-self.start['x'],q['z']-self.start['z'])>self.spec['outside']
        if out and self.exit is None:
            self.exit=t
        if self.spec['lane']=='off':
            if t>=self.spec['limit'] and self.hits==0 and safe:
                self.stable=t
        elif safe and out:
            self.stable=t
        return self.stable is not None

    def extra(self):
        return dict(super().extra(),event_observed=self.first_hit is not None,attack_ticks=self.dig,underfoot_risk=self.bad,
                    breach=self.ready,dig_no_confirm=self.idle,place_attempts=self.place,
                    spent=self.spent,empty_places=max(0,self.place-self.spent),
                    falls=self.fall,retreat_ticks=self.retreat,first_hit=self.first_hit,
                    hits=self.hits,secondary_hits=max(0,self.hits-1),loss=self.start['life']-self.lowest,
                    recovered=self.recovered)


def Judge(job,start):
    return CaveJudge(job,start) if job['task']=='E2' else ToolJudge(job,start)
