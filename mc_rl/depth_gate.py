"""Opt-in depth checks for planned strides. No terrain labels or entity state."""
from math import isfinite
from time import perf_counter


def suspect(level, reason, pose):
    """Hard vetoes already protect the stride. Do not spend GPU time on them."""
    if level in ('emergency', 'block'):
        return None
    if level == 'caution':
        return reason
    if pose.pitch > 12:
        return 'down'
    return None


class DepthGate:
    def __init__(self, infer):
        self.infer = infer
        self.reset()

    def reset(self):
        self.last = self.height = self.probe = None

    def check(self, frame, p, action, level, reason):
        if level in ('block', 'emergency'):
            return {'status': 'veto'}
        tag = suspect(level, reason, p)
        previous = self.last
        age = p.t-previous.t if previous else float('inf')
        near = (0 <= age <= 4 and p.distance(previous) <= .6
                and abs(p.y-previous.y) <= .4 and abs(p.pitch-previous.pitch) <= 4
                and abs((p.yaw-previous.yaw+180)%360-180) <= 7)
        follow = self.probe is not None and 0 < p.t-self.probe <= 16
        if near and not follow and self.height is not None:
            result = dict(status='reuse', age=age)
        else:
            interval = 12 if action in ('forward_jump','sprint_jump') else 32
            if not follow and not tag and 0 <= age < interval:
                return {'status':'skip'}
            start = perf_counter()
            height = self.infer(frame,p.pitch)
            self.height = float(height) if height is not None and isfinite(height) else None
            self.last = p
            result = dict(status='call', trigger='recheck' if follow else tag or 'periodic',
                          ms=round(1000*(perf_counter()-start),3))
        h = self.height
        verdict = 'unknown' if h is None else 'pass'
        if h is not None and h >= 2:
            if h >= 3 or follow or p.pitch > 12:
                verdict = 'block'
            else:
                verdict = 'inspect'
                self.probe = p.t
        if verdict != 'inspect':
            self.probe = None
        return dict(result, height=h, verdict=verdict)


def load_depth():
    """Load only the verified local DA weights. Disabled variants need no transformers."""
    from PIL import Image
    from scripts.depth_infer import ASSETS, FILES, digest, predictor
    from scripts.depth_compare import geometry
    for name, (model, expected) in FILES.items():
        if model == 'da2mc' and digest(ASSETS/name) != expected:
            raise ValueError('Unexpected depth asset: '+name)
    predict = predictor('da2mc', device='cuda', half=True)

    def infer(frame, pitch):
        image = Image.fromarray(frame)
        if image.size != (512,512):
            raise ValueError('Expected a 512 square frame')
        crop = image.crop((172,172,340,340)).resize((512,512),Image.Resampling.BICUBIC)
        return geometry(predict(crop),pitch)[0]

    return DepthGate(infer)
