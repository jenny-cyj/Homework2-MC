"""Optional B-group RGB observation. Cache only within one frame."""
import cv2
import numpy as np
from mc_rl.coal_vision import _candidate, _from_candidate, detect_filtered
from mc_rl.coal_natural import _features, _natural
from mc_rl.coal_small import small_hint


def edge_hint(rgb):
    return _edge(rgb, _candidate(rgb))


def _edge(rgb, candidate):
    score,x,y,side=candidate
    if not (.5<=score<.8 and side==32 and min(x,511-x)<96 and 64<=y<320):
        return None
    left=0 if x<256 else 256
    crop=cv2.resize(rgb[64:320,left:left+256],(512,512),interpolation=cv2.INTER_NEAREST)
    hits=detect_filtered(crop)
    if hits:
        _,(l,t,r,b),conf=hits[0]
        if l<=2*(x-left)<r and t<=2*(y-64)<b:
            return dict(direction='left' if not left else 'right',score=conf,
                        box=[left+l/2,64+t/2,left+r/2,64+b/2])


def observe(rgb):
    """Return (source, payload). Only raw is a detector result, others are hints."""
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected uncompressed 512x512 RGB uint8')
    candidate = _candidate(rgb)
    raw = _from_candidate(rgb, candidate, True)
    if raw:
        return 'raw', raw
    edge = _edge(rgb, candidate)
    if edge:
        return 'edge', edge
    for partial in (False, True):
        small = small_hint(rgb, partial=partial)
        if small:
            return ('partial' if partial else 'small'), small
    point = _natural(rgb, _features(rgb, candidate))
    return ('natural', point) if point else ('none', None)


def observe_with_far(rgb):
    """Keep the existing priority. A far point is an observation cue only."""
    from mc_rl.coal_far import far_hint
    source, result = observe(rgb)
    if source != 'none':
        return source, result
    far = far_hint(rgb)
    return ('far', far) if far else ('none', None)
