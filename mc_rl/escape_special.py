"""Task-specific opt-ins, isolated from player navigation and training maps."""
from collections import deque
from math import hypot
import numpy as np
import torch

from mc_rl.day_safety import GroundView
from mc_rl.escape_walk import angle
from mc_rl.features import snapshot


def cues(rgb):
    im=rgb[165:345:2,225:287:2].astype(np.float32)
    r,g,b=im.transpose(2,0,1)
    sky=(b>r+23)&(b>g+12)&(g>125)
    luma=im.mean(2)
    spread=np.percentile(luma,95)-np.percentile(luma,5)
    return (min(1.,float(sky[:46].mean()*3.2)),min(1.,float(spread/110)),float(luma.mean()/255))


class Specialist:
    def __init__(self,base,task,model,forced,revision=1):
        self.base,self.task,self.forced,self.rev=base,task,forced,revision
        self.model=torch.jit.load(str(model),map_location='cpu').eval() if model else None
        self.reset()

    def reset(self):
        self.active=False
        self.release=self.trigger=self.origin=self.start=None
        self.t=self.active_ticks=0
        self.reason=''
        self.trace={}
        self.previous=None

    def begin(self,s,reason):
        self.trigger=self.t
        self.active=True
        self.origin=s
        self.reason='forced' if self.forced else reason

    def stop(self,reason):
        self.active=False
        self.release=self.t
        self.trace['handoff']=reason

    def choose(self,features,rule,mask):
        scores=rule
        if self.model:
            with torch.no_grad():
                scores=self.model(torch.tensor(features[None],dtype=torch.float32))[0][0].numpy()
        raw=int(np.argmax(scores))
        chosen=None if mask.all() else int(np.where(mask,-np.inf,scores).argmax())
        self.trace.update(decision=True,proposed=raw,executed=chosen,features=features.tolist(),
                          logits=scores.tolist(),mask=mask.tolist(),veto=chosen!=raw)
        return chosen

    def __call__(self,obs,view):
        s=snapshot(obs)
        image=obs['pov']
        self.trace=dict(phase='base',veto=False,decision=False)
        if self.start is None:
            self.start=s
        if self.trigger is None:
            if self.forced or self.detect(s,image):
                self.begin(s,self.reason)
        if self.active:
            self.active_ticks+=1
            a=view.action_space.no_op()
            if s['air']<300 or (self.task!='E5' and s['life']<self.start['life']):
                self.stop('risk')
            else:
                self.command(s,image,a)
        else:
            a=self.base(obs,view)
        self.trace.update(active=self.active,active_ticks=self.active_ticks,
                          trigger=self.trigger,release=self.release,reason=self.reason)
        self.previous=s
        self.t+=1
        return a


class Cave(Specialist):
    def reset(self):
        super().reset()
        self.scan=deque(range(4))
        self.f=np.zeros((4,8),np.float32)
        self.unsafe=np.zeros(4,bool)
        self.last=self.picked=None
        self.remaining=self.cover=self.surface=0

    def detect(self,s,img):
        self.reason='covered'
        self.cover=self.cover+1 if s['sky']<.5 and s['air']==300 else 0
        return self.cover>=12 and s['life']==self.start['life']

    def command(self,s,image,a):
        above=s['sky']>.5 and s['y']>=self.origin['y']+1.8
        self.surface=self.surface+1 if above else 0
        if self.active_ticks>212 or self.surface>=17:
            self.stop('budget' if self.surface<17 else 'in_daylight')
            return
        if not self.remaining and self.last is not None:
            moved=hypot(s['x']-self.last['x'],s['z']-self.last['z'])
            i=self.picked
            self.f[:,3]*=.68
            self.f[i,3]=float(moved<.66)
            self.f[:,4]*=.78
            if moved>=.66:
                self.f[(i+2)%4,4]=1
            self.f[:,5:7]=0
            self.f[(i+2)%4,5]=1
            self.f[i,6]=1
            self.f[:,7]=float(moved>=.66)
            self.scan.extend((i+j)%4 for j in range(4))
            self.last=None
        if self.scan:
            i=self.scan[0]
            self.trace.update(phase='inspect',toward=i)
            if abs(angle(i*90,s['yaw']))<1.5 and abs(s['pitch'])<1.5:
                self.f[i,:3]=cues(image)
                g=GroundView(image)
                self.unsafe[i]=g.lava() or g.water_path()
                self.scan.popleft()
            if self.scan:
                a['camera']=[-s['pitch'],angle(90*self.scan[0],s['yaw'])]
                return
        if not self.remaining:
            f=self.f
            mask=self.unsafe|(f[:,3]>.9)
            rule=f[:,0]*2.+f[:,2]+.4*f[:,1]-.5*f[:,4]-.8*f[:,3]
            self.picked=self.choose(f,rule,mask)
            if self.picked is None:
                self.stop('blocked')
                return
            self.last=s
            self.remaining=12 if self.rev==1 else 16
        self.trace.update(phase='passage',toward=self.picked)
        turn=angle(self.picked*90,s['yaw'])
        if abs(turn)>1.5 or abs(s['pitch'])>1.5:
            a['camera']=[-s['pitch'],turn]
            return
        terrain=GroundView(image)
        if terrain.water_path() or terrain.lava():
            self.trace['veto']=True
            self.stop('terrain')
            return
        a['forward']=a['jump']=1
        self.remaining-=1


def Special(base,task,model=None,forced=False,revision=1):
    from mc_rl.escape_dig import Digger
    from mc_rl.escape_support import Support
    if task=="E5":
        from mc_rl.escape_threat import Threat
        return Threat(base,task,model,forced,revision)
    cls={"E2":Cave,"E3":Digger,"E4":Support}[task]
    return cls(base,task,model,forced,revision)
