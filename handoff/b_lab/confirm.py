"""Optional crop confirmation. No new weights, no change to the base threshold or controller."""
from copy import copy
import cv2
import numpy as np
from archer import BowWatch

def confirm(model,rgb,region):
    """One high-recall region, up to two passes. Do not treat the cue as an object box."""
    cx,cy,_,h=[int(round(u*512)) for u in region]
    size=max(104,min(512,int(5.4*h)))
    left=max(0,min(512-size,cx-size//2+int(h*.15)))
    top=max(0,min(512-size,cy-size//2))
    patch=rgb[top:top+size,left:left+size]
    neutral=np.ptp(patch,axis=2)<8
    if neutral.mean()<.04:return []
    lo,hi=np.percentile(patch.mean(2)[neutral],[1,99.9])
    scale=190/max(10,hi-lo)
    # Preserve colour contrast on exposed stone. Suppress blue cast on water-heavy crops.
    r,g,b=patch[::5,::5].astype(np.int16).transpose(2,0,1)
    water=((b>r+9)&(b>g+6)).mean()>.16
    view=copy(model)
    for side in (256,320):
        view.side=side
        plane=patch if side==256 or not water else cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)[:,:,None].repeat(3,axis=2)
        image=np.uint8(np.clip((plane.astype(np.float32)-lo)*scale+18,0,255))
        for kind,score,(x,y,w,bh) in view.hostiles(image,bright=False):
            if kind!='skeleton' or score<.60:continue
            bx,by=left+size*x,top+size*y
            w,bh=size*w,size*bh
            if bh<24 or abs(cx-bx)>w*.5+16 or abs(cy-by)>bh*.5+16:continue
            return [dict(label=kind,score=float(score),side=side,
                         box=[float(z/512) for z in (bx,by,w,bh)])]
    return []

class VerifiedWatch(BowWatch):
    """Log extra evidence only. Do not turn a single detection into a steering request."""
    def __init__(self,model,active=False):
        self.model=model
        super().__init__(active)
    def reset(self):
        super().reset()
        self.review_at=0
    def check(self,t,rgb,s,log,priority):
        trigger=super().check(t,rgb,s,log,priority)
        if not priority and log.get('bow_hints') and t>=self.review_at:
            self.review_at=t+5
            log['bow_confirmation']=confirm(self.model,rgb,log['bow_hints'][0]['box'])
        return trigger
