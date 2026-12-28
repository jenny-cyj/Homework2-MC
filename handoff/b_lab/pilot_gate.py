"""Opt-in anti-wolf experiment. V5.1 remains frozen, with an independent higher-risk action veto."""
from muzzle import muzzle_veto,tilted_veto,profile_veto,oblique_veto
from near_veto import near_nonprey
from threat import Manager,wrap
import wolf_head
import torch
from mc_rl.day_vision import decode

def passes(box,old,p,red,yellow):
    return (p>=.94 and old[5]>=.06 and sum(old[:4])<.62 and red<.03 and yellow<.03 and
            box[4]>=.32 and .06<=box[3]<=.60)

class Pilot(Manager):
    def __init__(self,detector,weights,*,near=False,muzzle=False,tilt=False,profile=False,**kwargs):
        self.profile=profile
        self.tilt=tilt
        self.muzzle=muzzle
        self.near=near
        super().__init__(detector,**kwargs)
        self.head=wolf_head.load(weights)
    def reset(self):
        super().reset()
        self.lock=None
    @torch.inference_mode()
    def step(self,rgb,s,cmd,stage,*,emergency=False):
        act,g=super().step(rgb,s,cmd,stage,emergency=emergency)
        if not self.enabled or not self.wolf or stage!="hunt" or emergency or not act.get("attack"):
            return act,g
        if self.lock is not None:
            t,y,p=self.lock
            if self.tick-t<=6 and abs(wrap(s['yaw']-y))<9 and abs(s['pitch']-p)<9:
                g.update(reason='wolf_hold',takeover=True)
                return dict(act,attack=0),g
            self.lock=None
        im=torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0)
        boxes=[b for b in decode(self.det.proposals._predict(im),.06)[:14]
               if min(b[2:4])>.015 and abs(b[0]-.5)<b[2]/2+.055 and abs(b[1]-.5)<b[3]/2+.055]
        old=self.det.classify(self.det.wolf,rgb,boxes)
        scores=wolf_head.score(self.head,rgb,boxes)
        g['pilot']=[]
        for b,o,q in zip(boxes,old,scores):
            r,green,blue=wolf_head.crop(rgb,b,1.02).astype(float).transpose(2,0,1)
            red=float(((r>green*1.35)&(r>blue*1.5)&(r>90)).mean())
            yellow=float(((green>blue*1.55)&(r>blue*1.7)&(green>94)).mean())
            g['pilot'].append(dict(box=b,old=o,score=q,red=red,yellow=yellow))
            deny_close=self.near and near_nonprey(rgb,b,o)
            deny_face=self.muzzle and muzzle_veto(rgb,b,o)
            tilted=self.tilt and not (deny_face or deny_close) and tilted_veto(rgb,b,o)
            profile=self.profile and not (tilted or deny_face or deny_close) and profile_veto(rgb,b,o)
            angled=self.profile and not (profile or tilted or deny_face or deny_close) and oblique_veto(rgb,b,o)
            if angled or profile or tilted or deny_face or deny_close or passes(b,o,q,red,yellow):
                self.lock=self.tick,s['yaw'],s['pitch']
                g.update(reason='oblique_veto' if angled else 'profile_veto' if profile else 'tilted_veto' if tilted else ('near_nonprey' if deny_close else ('muzzle_veto' if deny_face else 'wolf_pilot')),takeover=True)
                return dict(act,attack=0),g
        return act,g
