"""Diagnostic for natural rock textures. Only process RGB, never pose or world data."""
import numpy as np
import cv2
from mc_rl.coal_vision import _candidate,_overlay

def features(rgb):
    return _features(rgb, _candidate(rgb))


def _features(rgb, candidate):
    score,x,y,side=candidate
    if score<.12 or side!=32 or _overlay(rgb,x,y,side):return
    p=rgb[max(y-16,0):y+16,max(x-16,0):x+16]
    gray=np.ptp(p,axis=2)<=4
    g=p[:,:,1]
    if gray.mean()<.38:return
    mid=np.median(g[gray])
    if mid<15:return
    dark=(gray & (g<.67*mid)&(g>.25*mid)).astype('uint8')
    stats=cv2.connectedComponentsWithStats(dark)[2][1:,4]
    stats=stats[stats>=2]
    if len(stats)<3:return
    vals=g[dark>0]
    return dict(x=x,y=y,score=score,n=len(stats),fill=round(float(dark.mean()),3),
        biggest=round(float(max(stats)/sum(stats)),2),ratio=round(float(np.median(vals)/mid),3),
        gap=round(float(((g[gray]>.67*mid)&(g[gray]<.78*mid)).mean()),3),
        bright=round(float((g[gray]>1.4*mid).mean()),3),odd=round(float(np.mean(vals%2)),2),
        grey=round(float(gray.mean()),2),mid=float(mid))

def eligible(v):
    """Only offer weak candidates with several distinct dark flecks."""
    return bool(v and .12<=v['score']<.8 and v['n']>=6 and .05<=v['fill']<=.22
                and v['biggest']<=.5 and .35<=v['ratio']<=.53
                and v['gap']<=.08 and v['bright']<=.20 and .20<=v['odd']<=.80)

def natural_hint(rgb):
    """Return an observation point, never a mining command or verified target."""
    if rgb.shape!=(512,512,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected uncompressed uint8 512x512 RGB')
    return _natural(rgb, features(rgb))


def _natural(rgb, v):
    if eligible(v):
        return dict(point=(v['x'],v['y']),support=v['score'])
    point=local_points(rgb)
    if point:
        return dict(point=point,support=None)
    return None

def local_points(rgb):
    r,g,b=cv2.split(rgb)
    grey=(cv2.max(cv2.max(r,g),b)-cv2.min(cv2.min(r,g),b)<=4).astype(np.uint8)
    def total(m):
        return cv2.boxFilter(m,cv2.CV_32F,(15,15),normalize=False,borderType=cv2.BORDER_CONSTANT)
    count=total(grey)
    mean=total(grey*g)/np.maximum(count,1)
    mask=(grey & (count>=80)&(g<.71*mean)&(g>.26*mean)&(mean>=20)).astype('uint8')
    mass=total(mask)
    peaks=(mass==cv2.dilate(mass,np.ones((15,15),np.uint8)))&(mass>=12)&(mass<=64)
    _,_,_,centers=cv2.connectedComponentsWithStats(peaks.astype('uint8'))
    candidates=[]
    for x,y in centers[1:].round().astype(int):
        if not (8<=x<504 and 8<=y<504):continue
        region=np.s_[y-7:y+8,x-7:x+8]
        a=g[region][grey[region]>0]
        if len(a)<100:continue
        med=np.median(a)
        # Only search soil/stone boundaries. Very bright gravel and
        # all-grey attack overlays were false positives in development.
        if med>120:continue
        context=rgb[max(0,y-32):y+32,max(0,x-32):x+32].astype(np.float32)
        cr,cg,cb=context.transpose(2,0,1)
        if np.mean((cr>1.1*cg)&(cg>1.1*cb))<.01:continue
        dark=a[a<.67*med]
        if len(dark)<12 or np.mean((a>=.67*med)&(a<.79*med))>.065:continue
        ratio=np.median(dark)/med
        if not .37<=ratio<=.56 or not .2<=np.mean(dark%2)<=.8:continue
        if np.mean(a>1.35*med)>.03 or np.min(dark)<.22*med:continue
        stats=cv2.connectedComponentsWithStats(mask[region])[2][1:,4]
        if len(stats)<4 or max(stats)>.5*sum(stats):continue
        if _overlay(rgb,x,y,18):continue
        candidates.append((len(stats),int(x),int(y)))
    if candidates:return max(candidates)[1:]
