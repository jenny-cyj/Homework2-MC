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
