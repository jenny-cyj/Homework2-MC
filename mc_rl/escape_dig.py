"""E3. Break only the wall at eye height and keep a lower block as a stair."""
import numpy as np

from mc_rl.day_safety import GroundView
from mc_rl.escape_special import Specialist, angle


def texture(rgb):
    patch=rgb[201:301:2,214:298:2].astype(np.float32)
    red,green,blue=patch.transpose(2,0,1)
    brown=float(np.mean((red>green*1.10)&(green>blue*1.09)))
    r,g,b=rgb[45:163:2,207:305:2].astype(np.int16).transpose(2,0,1)
    sky=float(np.mean((b>g+9)&(g>130)&(b>r+20)))
    return brown,sky,min(1.,float(patch.std()/75))


def opened(rgb):
    r,g,b=rgb[182:218,237:275].astype(np.int16).transpose(2,0,1)
    return float(((b>g+9)&(g>130)&(b>r+20)).mean())>.58


class Digger(Specialist):
    def reset(self):
        super().reset()
        self.k=self.ticks=self.walk=0
        self.f=np.zeros((4,7),np.float32)
        self.unsafe=np.zeros(4,bool)
        self.picked=None
        self.phase='scan'
        self.tool_wait=0

    def detect(self,s,img):
        self.reason='shaft_wall'
        return (self.t>=8 and abs(s['pitch'])<6 and not opened(img) and
                abs(s['x']-self.start['x'])<.34 and abs(s['z']-self.start['z'])<.34)

    def command(self,s,img,a):
        self.trace['phase']=self.phase
        if self.active_ticks>=256:
            self.stop('budget')
            return
        if self.phase=='scan':
            self.trace['toward']=self.k
            if abs(s['pitch'])<1.5 and abs(angle(self.k*90,s['yaw']))<1.5:
                self.f[self.k,:3]=texture(img)
                self.f[self.k,5:]=float(s['wooden_pickaxe']>0),1
                g=GroundView(img)
                self.unsafe[self.k]=g.lava() or g.water_path()
                self.k+=1
            if self.k<4:
                a['camera']=[-s['pitch'],angle(90*self.k,s['yaw'])]
                return
            self.phase='select'
        if self.phase=='select':
            f=self.f
            self.picked=self.choose(f,.72*f[:,0]+.84*f[:,1]-f[:,3],self.unsafe|(f[:,3]>0))
            if self.picked is None:
                self.stop('no_safe_side')
                return
            self.ticks=0
            self.phase='cut'
        turn=angle(self.picked*90,s['yaw'])
        if abs(turn)>1.5 or abs(s['pitch'])>1.5:
            a['camera']=[-s['pitch'],turn]
            return
        g=GroundView(img)
        if g.lava() or g.water_path():
            self.trace['veto']=True
            self.stop('terrain')
            return
        if self.phase=='cut':
            if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe' and self.tool_wait<4:
                a['equip']='wooden_pickaxe'
                self.tool_wait+=1
                return
            if self.ticks and (opened(img) or s['cobblestone']>self.origin['cobblestone'] or
                               s['dirt']>self.origin['dirt']):
                self.phase='ascend'
                self.trace['breach']=True
            elif self.ticks>=175:
                self.f[self.picked,3]=1
                self.f[:,4]=0
                self.f[self.picked,4]=1
                self.phase='select'
                return
            else:
                self.ticks+=1
                a['attack']=1
                return
        self.walk+=1
        if self.walk>47:
            self.stop('no_ascent')
        elif s['y']>=self.origin['y']+1.98 and abs(s['y']-round(s['y']))<.005 and self.walk>=15:
            self.stop('climbed')
        else:
            a['forward']=a['jump']=1
