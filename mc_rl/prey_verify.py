"""Optional crop verifier, after the existing wolf guard. No pickle or sklearn at runtime."""
import numpy as np
from PIL import Image
from mc_rl.prey_guard import GuardedPrey


def features(rgb, box):
    x,y,w,h = box[:4]
    bounds = np.clip(np.rint(np.array([x-w/2,y-h/2,x+w/2,y+h/2])*512),0,512).astype(int)
    l,t,r,b = bounds
    crop = rgb[t:b,l:r]
    if not crop.size:
        raise ValueError('Empty prey crop')
    patch = np.asarray(Image.fromarray(crop).resize((20,20),Image.Resampling.BILINEAR),dtype=np.float32)/255
    result = [w,h,w/h,x,y]
    for a in (patch,patch[4:16,4:16]):
        red,green,blue = a.reshape(-1,3).T
        for channel in (red,green,blue,red-green,blue-green,np.ptp(a,axis=2)):
            result.extend([channel.mean(),channel.std(),channel.min(),channel.max()])
        for axis in (0,1):
            diff = np.abs(np.diff(a,axis=axis))
            result.extend([diff.mean(),diff.std(),(diff>.12).mean()])
        result.extend([(green>red+.04).mean(),(blue>red+.05).mean(),
                       (red>green+.12).mean(),(np.ptp(a,axis=2)<.04).mean()])
    return np.array(result,dtype=np.float32)


class VerifiedPrey(GuardedPrey):
    def __init__(self, detector, weights, cutoff=.35):
        super().__init__(detector)
        self.cutoff = cutoff
        with np.load(weights,allow_pickle=False) as data:
            self.nodes = data['nodes']
            self.roots = data['roots']

    def score(self,rgb,box):
        x = features(rgb,box)
        idx = self.roots
        while True:
            feature,threshold,left,right,value = self.nodes[idx].T
            active = feature >= 0
            if not active.any():
                return float(value.mean())
            child = np.where(x[feature.astype(int)]<=threshold,left,right)
            idx = np.where(active,child,idx).astype(int)

    def candidates(self,pov,threshold):
        boxes = super().candidates(pov,threshold)
        if threshold < .30:
            return boxes
        kept = [b for b in boxes if self.score(pov,b) >= self.cutoff]
        self.rejected += len(boxes) - len(kept)
        return kept


class RecallPrey(VerifiedPrey):
    """Optional U1 acquisition. The fifth value is a policy score, not a probability."""
    acquire_at = .30

    def candidates(self, pov, threshold):
        if threshold == .16:
            # Preserve the tracker's weak association checks (score below .30).
            boxes = GuardedPrey.candidates(self, pov, .15)
            kept = []
            for box in boxes:
                if box[4] >= .17:
                    kept.append(box)
                elif min(box[2:4]) >= .018 and max(box[2:4]) >= .04 and self.score(pov, box) >= .80:
                    kept.append([*box[:4], .17])
            self.rejected += len(boxes) - len(kept)
            return kept
        if threshold != self.acquire_at:
            return super().candidates(pov, threshold)
        from mc_rl.visual_tracking import iou
        boxes = GuardedPrey.candidates(self, pov, .15)
        kept = []
        for box in sorted(boxes, key=lambda b: -b[4]):
            if min(box[2:4]) < .018 or max(box[2:4]) < .04:
                continue
            weak = box[4] <= self.acquire_at
            if self.score(pov, box) < (.80 if weak else self.cutoff):
                continue
            if any(iou(box, other) >= .50 for other in kept):
                continue
            # Admit verified weak detections at the gate, below all original strong boxes.
            kept.append([*box[:4], self.acquire_at] if weak else box)
        self.rejected += len(boxes) - len(kept)
        return kept
