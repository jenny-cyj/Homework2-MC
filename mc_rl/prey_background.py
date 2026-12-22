"""Optional RGB-only rejection of three observed false positives, before target selection."""
import numpy as np


def background_reason(pov,box):
    u,v,w,h = box[:4]
    height,width = pov.shape[:2]
    left,right = np.clip(np.rint([(u-w/2)*width,(u+w/2)*width]),0,width).astype(int)
    top,bottom = np.clip(np.rint([(v-h/2)*height,(v+h/2)*height]),0,height).astype(int)
    patch = pov[top:bottom,left:right]
    if patch.size==0:
        return None
    r,g,b = patch.reshape(-1,3).astype(np.float32).T
    # A clipped white square surrounded by blue sky. White wool alone is insufficient.
    if ((np.minimum(np.minimum(r,g),b)>251).mean()>.24 and
            ((b>195)&(b>g+25)&(g>r+15)).mean()>.12):
        return 'sun'
    if ((r>180)&(g>140)&(b<65)&(r>g)).mean()>.32:
        return 'yellow_flower'
    # Mushroom caps have a narrow hue over several brightness levels.
    brown = (r>60)&(abs(g-.75*r)<.024*r)&(abs(b-.587*r)<.024*r)
    if brown.mean()>.19 and np.std(r[brown])>14:
        return 'brown_mushroom'
    return None


class BackgroundGuard:
    """Wrap the existing wolf-filtered detector, without changing scores or thresholds."""
    def __init__(self,detector):
        self.detector = detector

    def candidates(self,pov,threshold):
        return [b for b in self.detector.candidates(pov,threshold)
                if background_reason(pov,b) is None]
