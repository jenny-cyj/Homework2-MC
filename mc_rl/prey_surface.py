"""Optional U1 stone-surface rejection and second detector for empty views."""
import numpy as np

from mc_rl.prey_guard import wolf_like
from mc_rl.prey_verify import RecallPrey


def stone_fraction(rgb):
    channel = rgb[:,:,0]
    return ((np.ptp(rgb,axis=2) <= 3) & (channel > 48) & (channel < 165)).mean()


def continuous_stone(rgb, box):
    """Require mid-grey texture both inside and beyond the bottom of the box."""
    x,y,w,h = box[:4]
    height,width = rgb.shape[:2]
    l,r = np.clip(np.rint(np.array([x-w/2,x+w/2])*width).astype(int),0,width)
    t,b = np.clip(np.rint(np.array([y-h/2,y+h/2])*height).astype(int),0,height)
    depth = (b-t)//2
    if r-l < 16 or depth < 8 or b+depth > height:
        return False
    return (stone_fraction(rgb[t:b,l:r]) >= .60 and
            stone_fraction(rgb[b:b+depth,l:r]) >= .75)


class TerrainAwarePrey(RecallPrey):
    def __init__(self, detector, weights, secondary=None):
        super().__init__(detector,weights)
        self.secondary = secondary

    def candidates(self, pov, threshold):
        boxes = super().candidates(pov,threshold)
        if threshold not in (.16,self.acquire_at):
            return boxes
        keep = [b for b in boxes if not continuous_stone(pov,b)]
        self.rejected += len(boxes)-len(keep)
        if keep or self.secondary is None:
            return keep
        from mc_rl.visual_tracking import iou
        for box in self.secondary.candidates(pov,.30):
            if (min(box[2:4]) < .018 or max(box[2:4]) < .04 or
                    wolf_like(pov,box) or continuous_stone(pov,box) or
                    self.score(pov,box) < self.cutoff or
                    any(iou(box,b) >= .5 for b in keep)):
                continue
            keep.append(box)
        return keep
