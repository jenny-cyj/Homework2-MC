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

def rescue(model,rgb,focus=False):
    if not suitable(rgb):return []
    # Central view for a dim distant target. Then retain peripheral vision
    # with a separate full-frame stretch, using a shared frozen detector.
    v=copy(model)
    views=[(256,171),(384,0)]
    if focus:views.append((256,206))
    for side,left in views:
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
            if left==206 and (p<.72 or not (.16<w/h<.87 and .18<x<.82 and .12<y<.88 and .23<=h<=.73)):continue
            x,y,w,h=[float((q*len(image)+(left if i<2 else 0))/512)
                       for i,q in enumerate((x,y,w,h))]
            return [(k,p,[x,y,w,h],{171:'center',0:'stretch',206:'focus'}[left])]
    return []

def water_view(model,rgb):
    """Confirm the same skeleton at two resolutions after reducing the blue water cast."""
    a=rgb.astype(np.int16)
    if not 6<a[::8,::8].mean()<33:return []
    r,g,b=a.transpose(2,0,1)
    if ((b>r+9)&(b>g+6)).mean()<.04:return []
    neutral=np.ptp(a,axis=2)<8
    if neutral.mean()<.04:return []
    lo,hi=np.percentile(a.mean(2)[neutral],[2,99.95])
    val=a.min(axis=2).astype(np.float32)
    gray=np.uint8(np.clip((val-lo)*(197/max(hi-lo,9))+23,0,255))
    view=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    det=copy(model)
    first=[]
    for side in (256,320):
        det.side=side
        for k,p,box in Cave.hostiles(det,view,bright=False):
            x,y,w,h=box
            if not (k=='skeleton' and p>=.60 and .06<=h<=.82 and .14<=w/h<=1.16
                    and 0<x<1 and 0<y<1):continue
            if side==256:
                first.append((p,box))
                continue
            for q,(xx,yy,ww,hh) in first:
                dx=min(w,ww,(w+ww)*.5-abs(x-xx))
                dy=min(h,hh,(h+hh)*.5-abs(y-yy))
                if min(dx,dy)<=0:continue
                if dx*dy/(w*h+ww*hh-dx*dy)>.48:
                    return [(k,min(p,q),box,'water_gray')]
        if not first:return []
    return []

def clipped_side(box):
    """A very narrow edge fragment can be the held tool alone."""
    x,y,w,h=box
    return w<.12 and (x-w*.5<.006 or x+w*.5>.994)

class LowLight(Cave):
    focus=False
    water_contrast=False
    def hostiles(self,rgb,bright=True):
        self.extra=[]
        self.fragments=[]
        baseline=super().hostiles(rgb,bright)
        if bright and not any(p>=.60 and b[3]>=.043 for k,p,b in baseline):
            if self.water_contrast:self.extra=water_view(self,rgb)
            if not self.extra:self.extra=rescue(self,rgb,self.focus)
        if self.water_contrast and self.extra and clipped_side(self.extra[0][2]):
            self.fragments,self.extra=self.extra,[]
        return baseline+[(k,p,b) for k,p,b,_ in self.extra]
