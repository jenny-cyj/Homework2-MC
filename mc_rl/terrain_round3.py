"""Round 3 optional CPU heads. Inference only needs RGB and (for drop estimates) pitch."""
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from mc_rl.terrain_review import TerrainReview, heat
from mc_rl.terrain_round2 import LABELS, backbone, classifier, features


def depth_head():
    from torch import nn
    return nn.Sequential(nn.Linear(264,96), nn.ReLU(), nn.Linear(96,32),
                         nn.ReLU(), nn.Linear(32,1))


def positioned(x, index):
    import torch
    xy = torch.stack((index%128,index//128),dim=1)
    return torch.cat((x,(xy.float()+.5)/64-1),dim=1)


def distance_map(head, f):
    import torch
    idx = torch.arange(len(f),device=f.device)
    return head(positioned(f,idx)).flatten().exp().clamp(.3,64).reshape(128,128)


def drop_estimate(depth, pitch):
    from scripts.depth_compare import geometry
    # Match the field of view of the original DA projection on 512-square frames.
    crop = cv2.resize(depth[43:85,43:85],(512,512),interpolation=cv2.INTER_LINEAR)
    return geometry(crop,pitch)[0]


def confirmed_depth(fast, full):
    """One gate owns temporal state. Only an uncertain or >=2 estimate needs a second pass."""
    from mc_rl.depth_gate import DepthGate

    def infer(frame, pitch):
        height = fast(frame,pitch)
        if height is not None and isfinite(height) and height<2:
            return height
        return full(frame,pitch)

    return DepthGate(infer)


class Round3Model:
    """Local assets only. No persistent frame cache or cross-agent history."""
    def __init__(self, folder, encoder):
        import torch
        self.net = backbone(Path(encoder))
        self.segment = classifier()
        self.depth = depth_head()
        for head,name in ((self.segment,'seg'),(self.depth,'depth')):
            head.load_state_dict(torch.load(Path(folder)/(name+'.pt'),map_location='cpu',
                                            weights_only=True))
            head.eval().requires_grad_(False)

    def __call__(self, frame):
        f = features(self.net,frame)
        return self.segment(f).softmax(1).T.reshape(-1,128,128).numpy()

    def infer(self, frame, pitch):
        if frame.shape!=(512,512,3):
            raise ValueError('Expected 512x512 RGB')
        return drop_estimate(distance_map(self.depth,features(self.net,frame)).numpy(),pitch)


def hot_region(mask):
    return mask[int(.43*128):,int(.14*128):int(.86*128)]


def semantic_alarm(p):
    """Standalone diagnostic with V1's same seven filled 2x2 patches."""
    a = hot_region(p[1]+p[2]) >= .8
    blocks = a[:-1,:-1] & a[:-1,1:] & a[1:,:-1] & a[1:,1:]
    return bool(blocks.sum() >= 7)


class Round3Review(TerrainReview):
    """Keep the V1 veto and wood filter. Only restore saturated, connected lava."""
    def __init__(self, model):
        super().__init__(model)

    def _heat(self, view, pov, recent, *, queued=False):
        source, hot, fire, used = heat(view,pov,recent=recent)
        base = source, hot, fire, used, '', 0.
        area = hot_region(view.hot)
        if not area.any() or (queued and hot):
            return base
        if not hot:
            step = max(1,len(pov)//128)
            r,_,b = hot_region(pov[::step,::step]).astype(np.int16).transpose(2,0,1)
            strong = area & (r>=193) & (5*b<r)
            if strong.sum()<5:
                return base
        probs = hot_region(self.segment(pov).transpose(1,2,0))
        means = probs[area].mean(0)
        label = LABELS[int(means.argmax())]
        if not hot:
            agreed = strong & (probs[:,:,1]>=.9)
            _,_,stats,_ = cv2.connectedComponentsWithStats(agreed.astype(np.uint8))
            if np.any(stats[1:,4]>=5):
                hot,source = True,'seg_fragment'
        return source,hot,fire or bool(hot and means[2]>=.65),True,label,float(means.max())
