"""E5 escape after a public HP decrease. No entity locations, event log or privileged labels."""
from collections import deque
from math import hypot
import numpy as np

from mc_rl.escape_special import Specialist, angle, cues
from mc_rl.day_safety import GroundView


def center_exit(image):
    """Small strafe corrections when the visible exit is next to a wall."""
    r,g,b=image[155:326:2,48:464:2].astype(np.int16).transpose(2,0,1)
    sky=(b>g+12)&(b>r+20)&(g>100)
    columns=np.flatnonzero(sky.sum(axis=0)>=5)*2+48
    if len(columns)<14 or len(columns)>158:
        return None
    left,right=np.percentile(columns,[5,95])
    if right<274 and (left+right)/2<221:
        return 'left'
    if left>238 and (left+right)/2>291:
        return 'right'
    return None


class Threat(Specialist):
    def reset(self):
        super().reset()
        self.scan=deque(range(4))
        self.f=np.zeros((4,8),np.float32)
        self.mask=np.zeros(4,bool)
        self.move=self.calm=0
        self.last=None
        self.direction=0

    def detect(self,s,img):
        self.reason='hp_loss'
        if self.previous is None or s['life']>=self.previous['life']:
            return False
        self.mark(s)
        return True

    def mark(self,s):
        dx,dz=s['x']-self.previous['x'],s['z']-self.previous['z']
        if hypot(dx,dz)>.06:
            self.f[:,3]=0
            self.f[int(np.argmax([dz,-dx,-dz,dx])),3]=1

    def command(self,s,img,a):
        self.calm+=1
        if self.previous and s['life']<self.previous['life']:
            self.calm=0
            self.mark(s)
        if self.active_ticks>145 or (s['sky']>.5 and self.calm>=36):
            self.stop('budget' if self.active_ticks>145 else 'calm_in_daylight')
            return
        if self.last is not None and not self.move:
            dx,dz=s['x']-self.last['x'],s['z']-self.last['z']
            self.f[:,4]*=.65
            self.f[self.direction,4]=hypot(dx,dz)<.7
            self.f[:,5]=0
            self.f[self.direction,5]=1
            self.f[:,3]*=.35
            self.scan.extend((self.direction+j)%4 for j in range(4))
            self.last=None
        if self.scan:
            k=self.scan[0]
            self.trace.update(phase='inspect',toward=k)
            if abs(angle(k*90,s['yaw']))<1.5 and abs(s['pitch'])<1.5:
                sky,spread,mean=cues(img)
                r,g,b=img[220:470:2,136:376:2].astype(np.int16).transpose(2,0,1)
                eyes=((r>84)&(r>2*g+25)&(r>2*b+18)).sum()
                self.f[k,0:3]=[max(sky,spread*.65),mean,min(1.,eyes/10.)]
                terrain=GroundView(img)
                self.mask[k]=terrain.water_path() or terrain.lava()
                self.scan.popleft()
            if self.scan:
                a['camera']=[-s['pitch'],angle(self.scan[0]*90,s['yaw'])]
                return
        if not self.move:
            f=self.f
            f[:,6:]=s['life']/20,float(s['sky']>.5)
            rule=f[:,0]+f[:,1]-1.5*f[:,2]+.35*f[:,3]-.42*f[:,4]
            self.direction=self.choose(f,rule,self.mask)
            if self.direction is None:
                self.stop('unsafe')
                return
            self.last=s
            self.move=17 if self.rev==2 else 13
        self.trace.update(phase='retreat',toward=self.direction)
        turn=angle(self.direction*90,s['yaw'])
        if abs(turn)>1.5 or abs(s['pitch'])>1.5:
            a['camera']=[-s['pitch'],turn]
            return
        if self.rev==3:
            steer=center_exit(img)
            if steer and not (GroundView(img).water_path() or GroundView(img).lava()):
                a[steer]=1
                self.trace['alignment']=steer
        a['forward']=a['sprint']=1
        self.move-=1
