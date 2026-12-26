"""Opt-in U1 coal targeting from standard RGB. Scores are not probabilities."""
import cv2
import numpy as np


def _candidate(rgb, *, inspect_scale=None):
    # rank neutral, textured surfaces by the density of enclosed dark flecks
    red,g,blue=cv2.split(rgb)
    neutral=(cv2.max(cv2.max(red,g),blue)-cv2.min(cv2.min(red,g),blue)<=4)
    best=(0,0,0,0)
    for side in (32,64,128):
        size=side//4+1
        bg=cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((size,size),np.uint8))
        dark=(neutral & (g.astype(np.uint16)*5 < 3*bg.astype(np.uint16)) & (bg>=10))
        # Require neutral shoulders on opposite sides of each dark speck.
        clean=np.where(neutral,g,0)
        r=side//8
        span=np.pad(clean,r)
        hgt,wid=g.shape
        lr=np.minimum(span[r:r+hgt,:wid],span[r:r+hgt,2*r:])
        ud=np.minimum(span[:hgt,r:r+wid],span[2*r:,r:r+wid])
        dark &= (g.astype(np.uint16)*100 < 58*np.maximum(lr,ud).astype(np.uint16)) & (g.astype(np.uint16)*25 > 3*bg.astype(np.uint16))
        n,labels,stats,centers=cv2.connectedComponentsWithStats(dark.astype('uint8'))
        x,y,w,h,a=stats.T
        keep=(a>=3)&(w<side*.57)&(h<side*.57)&(a>.28*w*h)
        keep[0]=False
        dots=keep[labels].astype('float32')
        count=np.zeros_like(dots)
        pts=centers[keep].astype(int)
        count[pts[:,1],pts[:,0]]=1
        density=cv2.boxFilter(dots,-1,(side,side),borderType=cv2.BORDER_CONSTANT)
        hits=cv2.boxFilter(count,-1,(side,side),normalize=False,borderType=cv2.BORDER_CONSTANT)
        score=np.minimum(hits,8)*np.minimum(density,.20)
        _,v,_,(u,t)=cv2.minMaxLoc(score)
        if inspect_scale is not None:
            inspect_scale(side, score)
        if v>best[0]:best=(round(v,4),u,t,side)
    return best


def _accept(pov, x, y, side):
    """Reject broad grey ramps common along rock shadows."""
    half = side // 2
    patch = pov[max(0, y-half):y+half, max(0, x-half):x+half]
    gray = patch[:, :, 1][np.ptp(patch, axis=2) <= 4]
    if gray.size < 32:
        return False
    median = float(np.median(gray))
    return median > 0 and np.mean((gray > .60*median) & (gray < .80*median)) < .15


def _extent(pov, x, y, side):
    """Join nearby dark flecks, but do not grow into a deep shadow or another wall."""
    h = side // 2
    base = max(0, x-h), max(0, y-h), min(512, x+h), min(512, y+h)
    x0, y0 = max(0, x-2*side), max(0, y-2*side)
    crop = pov[y0:y+2*side, x0:x+2*side]
    g = crop[:, :, 1]
    reference = np.median(pov[base[1]:base[3], base[0]:base[2], 1])
    dots = ((np.ptp(crop, axis=2) <= 4) & (g < .62*reference) & (g > .16*reference))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dots.astype(np.uint8))
    valid = (stats[:,4] >= 3) & (stats[:,2] < side) & (stats[:,3] < side)
    valid[0] = False
    support = valid[labels].astype(np.uint8)
    k = 2*(side//5)+1
    joined = cv2.dilate(support, np.ones((k,k),np.uint8))
    _, clusters, stats, _ = cv2.connectedComponentsWithStats(joined)
    ids = clusters[base[1]-y0:base[3]-y0, base[0]-x0:base[2]-x0]
    if not ids.any():
        return base
    label = 1 + np.bincount(ids.ravel())[1:].argmax()
    left, top, w, height = map(int,stats[label,:4])
    if max(w,height) > 3*side:
        return base
    l, t = left+x0, top+y0
    return min(l,base[0]), min(t,base[1]), max(l+w,base[2]), max(t+height,base[3])


def _detect(pov, reject_cracks):
    """Return at most one local coal texture window in 512px xyxy coordinates."""
    if pov.shape != (512, 512, 3) or pov.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frame of shape (512, 512, 3)")
    return _from_candidate(pov, _candidate(pov), reject_cracks)


def _from_candidate(pov, candidate, reject_cracks):
    score, x, y, side = candidate
    if score < .8 or not _accept(pov, x, y, side):
        return []
    if reject_cracks and _overlay(pov, x, y, side):
        return []
    box = _extent(pov, x, y, side)
    return [('coal_ore', box, float(score))]


def _overlay(pov, x, y, side):
    """Empirical raw-frame cue, not reliable after resizing or JPEG."""
    h = side // 2
    p = pov[max(0, y-h):y+h, max(0, x-h):x+h]
    gray = p[:, :, 1][np.ptp(p, axis=2) <= 4]
    if gray.size < 32:
        return False
    median = np.median(gray)
    dark = gray[gray < .62 * median]
    bright = gray[gray >= median]
    # Require a varied dark palette and an unquantized surrounding surface.
    return (dark.size >= 32 and np.unique(dark).size >= 6 and
            not np.any(dark % 2) and np.mean(bright % 2) >= .10)


def detect(pov):
    """Original B detector, kept as the paired baseline."""
    return _detect(pov, False)


def detect_filtered(pov):
    """Experimental U1 callable for uncompressed 512px RGB."""
    return _detect(pov, True)
