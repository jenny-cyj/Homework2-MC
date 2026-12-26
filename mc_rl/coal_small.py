"""Optional observation only, for distant compact clusters on neutral surfaces."""
import cv2
import numpy as np
from mc_rl.coal_vision import _overlay

def small_hint(rgb, *, partial=False):
    if rgb.shape!=(512,512,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected raw 512x512 RGB uint8')
    r,g,b=cv2.split(rgb)
    grey=cv2.max(cv2.max(r,g),b)-cv2.min(cv2.min(r,g),b)<=4
    bg=cv2.blur(g,(15,15)).astype(np.float32)
    mask=(grey & (g<.68*bg) & (g>.14*bg) & (bg>=12)).astype(np.uint8)
    joined=cv2.dilate(mask,np.ones((7,7),np.uint8))
    best=None
    for l,t,w,h,_ in cv2.connectedComponentsWithStats(joined)[2][1:]:
        w,h=int(w-6),int(h-6)
        if not (7<=h<=34 and 7<=w<=55 and .55<=w/h<=2.4):
            continue
        l,t=int(l+3),int(t+3)
        x,y=l+w//2,t+h//2
        if l<3 or t<3 or l+w>509 or t+h>509:continue
        patch=mask[t:t+h,l:l+w]
        fill=patch.mean()
        if not .07<=fill<=.36:continue
        region=np.s_[t-3:t+h+3,l-3:l+w+3]
        if grey[region].mean()<.95:
            if not partial or grey[t:t+h,l:l+w].mean()<.94 or grey[region].mean()<.70:
                continue
            # Only relax the margin for foliage, never for a bare step or sky.
            if not np.any((g[region]>r[region]*1.1)&(g[region]>b[region]*1.2)):
                continue
        # A small isolated ore face has a fairly uniform stone background.
        local=g[t:t+h,l:l+w]
        median=np.median(local)
        if np.mean(local>1.30*median)>.005:continue
        dark=local[local<.68*median]
        if not len(dark):continue
        if not np.any(dark%2):
            # Shaded ore can quantize to even intensities too. Keep the
            # overlay veto below and require contrast plus varied dark tones.
            if not partial or not 3<=len(np.unique(dark))<=5 or np.median(dark)>.52*median:
                continue
        stats=cv2.connectedComponentsWithStats(patch)[2][1:,4]
        if len(stats)<5 or stats.max()>.48*stats.sum():continue
        if _overlay(rgb,x,y,max(w,h)+6):continue
        score=min(len(stats),10)*min(.20,fill)
        if score>=.72 and (not best or score>best['support']):
            best=dict(box=[l,t,l+w,t+h],support=float(score))
    return best
