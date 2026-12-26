"""Small RGB components with pig chromaticity supported by multiple maps."""
import cv2
import numpy as np
from mc_rl.prey_surface import TerrainAwarePrey


def chroma(pixels):
    red,green,blue = pixels.T.astype(np.int32)
    denom = np.maximum(red,1)
    return (green*64//denom).clip(0,63)*32 + ((green-blue)*128//denom+16).clip(0,31)


def pig_boxes(rgb, palette, *, tracking=False):
    if rgb.shape != (512,512,3) or rgb.dtype != np.uint8:
        raise ValueError('Expected 512x512 RGB uint8')
    if palette.shape == (34816,):
        from mc_rl.visual_tracking import iou
        boxes = pig_boxes(rgb, palette[:2048], tracking=tracking)
        for b in supplemental_boxes(rgb, palette[2048:], tuple(boxes)):
            if not any(iou(b,c)>.15 for c in boxes):
                boxes.append(b)
        return boxes
    # Only materialize chromaticity for plausible pixels.
    red,green,blue = cv2.split(rgb)
    possible = cv2.inRange(cv2.subtract(red,green),23,140)
    possible[red < 55] = 0
    possible[cv2.absdiff(green,blue)>12] = 0
    mask = possible.astype(bool)
    if not mask.any():
        return []
    pixels = rgb[mask]
    possible[mask] = palette[chroma(pixels)]
    # Shaded faces can shift toward blue. Grow from high-support seed pixels
    # only, within a small neighbourhood, without accepting whole brown logs.
    loose = np.zeros_like(possible)
    r,g,b = pixels.astype(np.int32).T
    loose[mask] = (2*g >= r) & (5*g < 4*r) & (g-b <= 6)
    support = cv2.dilate(possible,np.ones((9,9),np.uint8))
    closed = cv2.morphologyEx(loose & support,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(closed)
    boxes = []
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i])
        if not (8 <= w <= 68 and 5 <= h <= 60 and .48 <= w/h <= 3):
            continue
        if area < .40*w*h:
            continue
        sl = np.s_[y:y+h,x:x+w]
        hits = (labels[sl]==i) & (possible[sl]>0)
        if hits.sum() < max(28,.15*area):
            continue
        tone = red[sl][hits]
        if np.ptp(tone)<12 or len(np.unique(tone))<5:
            continue
        # A shaded block can have several brightness levels but a nearly
        # constant channel ratio. Damage flashes often saturate red with G=B.
        greens = green[sl][hits]
        if np.std(greens.astype(np.float32)/tone) < .018:
            continue
        if not tracking and (greens == blue[sl][hits]).mean() > .90 and (tone > 220).mean() > .10:
            continue
        # Allow a little space for legs and dark outlines. Never inflate to the YOLO gate.
        l,t,r,b = max(0,x-1),max(0,y-1),min(512,x+w+1),min(512,y+h+2)
        if min(r-l,b-t) >= 8 and max(r-l,b-t) >= 10:
            boxes.append([(l+r)/1024,(t+b)/1024,(r-l)/512,(b-t)/512,.30])
    return boxes


class PigPrey(TerrainAwarePrey):
    small_prey = True

    def __init__(self, detector, weights, palette):
        super().__init__(detector,weights)
        self.palette = np.load(palette,allow_pickle=False)
        if self.palette.shape not in ((2048,), (34816,)) or self.palette.dtype != np.uint8:
            raise ValueError('Invalid pig palette')

    def candidates(self,pov,threshold):
        boxes = super().candidates(pov,threshold)
        if threshold not in (.30,.16):
            return boxes
        from mc_rl.visual_tracking import iou
        boxes = [b for b in boxes if min(b[2:4])>=.018 and max(b[2:4])>=.04]
        for b in pig_boxes(pov,self.palette,tracking=threshold == .16):
            if not any(iou(b,c)>.30 or
                       (abs(b[0]-c[0])<c[2]/2 and abs(b[1]-c[1])<c[3]/2) for c in boxes):
                boxes.append(b)
        return boxes


def supplemental_boxes(rgb, table, anchors):
    """Use the learned RGB histogram for shaded herds and blue night lighting."""
    bins = cv2.transform((rgb >> 3).astype(np.uint16), np.array([[1024,32,1]],np.float32))
    mask = table.ravel()[bins]
    if not mask.any():
        return
    # Connect shaded faces before testing size, so a patch of a large
    # animal does not become a second distant target.
    r,g,b = cv2.split(rgb)
    loose = cv2.inRange(cv2.subtract(r,g), 14, 125)
    loose[cv2.subtract(g,b)>18] = 0
    loose[cv2.subtract(b,g)>35] = 0
    loose[b>r] = 0
    # Tiny shaded pigs can touch brown terrain in the loose mask.
    if anchors:
        for box in _components(rgb, mask, mask, tiny=True):
            if any(max(abs(box[i]-a[i]) for i in (0,1)) <= 48/512 for a in anchors):
                yield box
    if np.any((mask != 0) & (cv2.subtract(b,g) >= 5)):
        yield from _components(rgb, mask, loose, tiny=False)


def _components(rgb, mask, region, *, tiny):
    closed = cv2.morphologyEx(region,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,labels,stats,_ = cv2.connectedComponentsWithStats(closed)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        x,y,w,h = map(int,(x,y,w,h))
        if x == 0 or y == 0 or x+w >= 512 or y+h >= 512:
            continue
        if tiny and max(w,h) > 12:
            continue
        if not (6 <= w <= 68 and 5 <= h <= 60 and .45 <= w/h <= 3 and area >= .45*w*h):
            continue
        sl = np.s_[y:y+h,x:x+w]
        keep = (labels[sl]==i) & (mask[sl]>0)
        if keep.sum() < max(22,.30*area):
            continue
        tone = rgb[sl][keep].astype(int)
        if not tiny and np.median(tone[:,2]-tone[:,1]) < 5:
            continue
        if np.ptp(tone[:,0]) < 12 or np.std(tone[:,1]/tone[:,0]) < .018:
            continue
        l,t,r,b = max(0,x-1),max(0,y-1),min(512,x+w+1),min(512,y+h+2)
        if w < 10:
            l,r = max(0,l-1),min(512,r+1)
        if min(r-l,b-t) >= 8 and max(r-l,b-t) >= 10:
            yield [(l+r)/1024,(t+b)/1024,(r-l)/512,(b-t)/512,.30]
