"""Optional distant texture hint. Never authorizes movement or attack."""
import cv2
import numpy as np
from mc_rl.coal_vision import _overlay


def far_hint(rgb):
    if rgb.shape != (512,512,3) or rgb.dtype != np.uint8:
        raise ValueError('Expected 512x512 uint8 RGB')
    r,g,b=cv2.split(rgb)
    grey=(cv2.max(cv2.max(r,g),b)-cv2.min(cv2.min(r,g),b)<=4).astype(np.uint8)
    def total(m,n):
        return cv2.boxFilter(m,cv2.CV_32F,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT)
    count=total(grey,11)
    mean=total(g*grey,11)/np.maximum(count,1)
    dots=(grey & (count>=90) & (g<.72*mean) & (g>.27*mean) & (mean>=18)).astype(np.uint8)
    # Rank small disconnected marks rather than large, contiguous dark edges.
    _,labels,stats,_=cv2.connectedComponentsWithStats(dots)
    size=stats[:,4]
    valid=(size>0)&(size<=14)
    valid[0]=False
    mass=total(valid[labels].astype(np.uint8),13)
    peak=(mass>=7)&(mass==cv2.dilate(mass,np.ones((15,15),np.uint8)))
    _,_,_,points=cv2.connectedComponentsWithStats(peak.astype('uint8'))
    ranked=[]
    for x,y in points.round().astype(int)[1:]:
        if not (7<=x<505 and 7<=y<505):continue
        roi=np.s_[y-6:y+7,x-6:x+7]
        vals=g[roi][grey[roi]>0]
        if len(vals)<145:continue
        med=np.median(vals)
        if not 20<=med<=90:continue
        context=np.s_[max(0,y-16):y+17,max(0,x-16):x+17]
        neutral=g[context][grey[context]>0]
        if np.mean(neutral>1.35*med)>.12:continue
        dark=vals[vals<.69*med]
        if not 7<=len(dark)<=48:continue
        if np.min(dark)<.22*med or np.max(vals)>1.38*med:continue
        if not .36<=np.median(dark)/med<=.59:continue
        if np.mean((vals>=.69*med)&(vals<.79*med))>.08:continue
        if not .13<=np.mean(dark%2)<=.87:continue
        ids=np.unique(labels[roi])
        sizes=size[ids[ids>0]]
        if len(sizes)<4 or sizes.max()>14 or _overlay(rgb,x,y,16):continue
        ranked.append((len(sizes),len(dark),int(x),int(y)))
    if ranked:
        clusters,_,x,y=max(ranked)
        return {'point':(x,y),'clusters':clusters}
