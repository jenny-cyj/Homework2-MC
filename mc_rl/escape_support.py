"""E4. Use observed material changes and actual vertical displacement to acknowledge a placement."""
from collections import deque
import numpy as np

from mc_rl.escape_special import Specialist, angle
from mc_rl.escape_dig import opened
from mc_rl.day_safety import GroundView


def overhead(image):
    # At pitch -85 a tall shaft has a narrow projection around the optical axis.
    r,g,b=image[239:273,239:273].astype(np.int16).transpose(2,0,1)
    return float(((b>g+9)&(g>130)&(b>r+20)).mean())>.58


class Support(Specialist):
    def reset(self):
        super().reset()
        self.phase='inspect'
        self.look=deque([0,1,2,3,4])
        self.space=np.zeros(4,bool)
        self.danger=np.zeros(4,bool)
        self.fail=self.age=0
        self.room=False

    def detect(self,s,img):
        self.reason='support_probe'
        return self.t>=6 and s['air']==300 and s['life']==self.start['life']

    def command(self,s,image,a):
        self.trace['phase']=self.phase
        n=s['dirt']+s['cobblestone']
        if self.active_ticks>128 or self.fail>1 or s['y']<self.start['y']-.45:
            self.stop('fall_or_budget')
            return
        if self.phase=='inspect':
            i=self.look[0]
            yaw=90*(i%4)
            pitch=-85. if i==4 else 0.
            if abs(angle(yaw,s['yaw']))>1.5 or abs(pitch-s['pitch'])>1.5:
                a['camera']=[pitch-s['pitch'],angle(yaw,s['yaw'])]
                return
            if i==4:
                self.room=opened(image) if self.rev==1 else overhead(image)
            else:
                self.space[i]=opened(image)
                g=GroundView(image)
                self.danger[i]=g.lava() or g.water_path()
            self.look.popleft()
            if self.look:
                j=self.look[0]
                a['camera']=[(-85 if j==4 else 0)-s['pitch'],angle((j%4)*90,s['yaw'])]
                return
            self.phase='select'
        if self.phase=='select':
            free=self.space&~self.danger
            f=np.zeros((3,7),np.float32)
            f[:,:4]=[min(n/3,1.),self.room,free.any(),min(self.fail*.5,1)]
            f[:,4:]=np.eye(3)
            mask=np.array([not self.room or n<1,not free.any(),False])
            rule=np.array([.7,1.,.2])
            choice=self.choose(f,rule,mask)
            self.age=0
            if choice==2:
                self.stop('abort')
                return
            if choice==1:
                self.phase='cross'
                self.dest=int(free.argmax())*90
            else:
                self.phase='rise'
                self.y=s['y']
                self.stock=n
                self.used=False
        self.trace['phase']=self.phase
        if self.phase=='rise':
            if abs(s['pitch']-88)>1.:
                a['camera']=[88-s['pitch'],0]
                return
            self.age+=1
            if self.age<3:
                a['jump']=1
            if s['y']-self.y>1.02 and not self.used:
                a['place']='dirt' if s['dirt'] else 'cobblestone'
                self.used=True
            if self.age>=15:
                ok=n<self.stock and s['y']>self.y+.9
                self.trace['placement_ok']=ok
                self.fail=0 if ok else self.fail+1
                self.phase='inspect'
                self.look.extend(range(5))
        else:
            turn=angle(self.dest,s['yaw'])
            if abs(s['pitch'])>1. or abs(turn)>1.:
                a['camera']=[-s['pitch'],turn]
                return
            g=GroundView(image)
            if g.lava() or g.water_path():
                self.stop('risk')
                return
            self.age+=1
            if self.age>26:
                self.stop('cross_complete')
                return
            a['forward']=1
            if self.age<=14:
                a['jump']=1
