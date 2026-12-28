"""Opt-in, conservative supplemental skeleton views in dim, neutral stone scenes."""
from copy import copy
import cv2
import numpy as np
from cave import Cave

def suitable(rgb):
    small=rgb[::8,::8]
    neutral=(np.ptp(small,axis=2)<10)&(small[:,:,1]>4)
    return (6<float(small.mean())<33 and neutral.mean()>=.34 and
            np.ptp(np.percentile(small[:,:,1],[1,99]))>=6)

def rescue(model,rgb):
    if not suitable(rgb):return []
    # Central view for a dim distant target. Then retain peripheral vision
    # with a separate full-frame stretch, using a shared frozen detector.
    v=copy(model)
    for side,left in ((256,171),(384,0)):
        v.side=side
        image=rgb[left:512-left,left:512-left]
        if left:
            image=cv2.convertScaleAbs(image,alpha=8)
        else:
            gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
            lo,hi=np.percentile(gray[::4,::4],[1,99.5])
            image=np.uint8(np.clip((image.astype(np.float32)-lo)*(184/max(8,hi-lo))+20,0,255))
        for k,p,(x,y,w,h) in Cave.hostiles(v,image,bright=False):
            if k!='skeleton' or p<.60 or len(image)*h<23:continue
            if w/h>1.5 or not (0<x<1 and 0<y<1):continue
            x,y,w,h=[float((q*len(image)+(left if i<2 else 0))/512)
                       for i,q in enumerate((x,y,w,h))]
            return [(k,p,[x,y,w,h],'center' if left else 'stretch')]
    return []

class LowLight(Cave):
    def hostiles(self,rgb,bright=True):
        self.extra=[]
        baseline=super().hostiles(rgb,bright)
        if bright and not any(p>=.60 and b[3]>=.043 for k,p,b in baseline):
            self.extra=rescue(self,rgb)
        return baseline+[(k,p,b) for k,p,b,_ in self.extra]
