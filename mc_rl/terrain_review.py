"""Opt-in C terrain sensor. No movement policy and no global episode state."""
from dataclasses import replace

import cv2
import numpy as np

from mc_rl.day_safety import GroundView
from mc_rl.terrain_observation import blue_evidence, finish_observation


def heat(view, frame, segment=None, recent=False):
    """Reject muted wood only when there is no saturated hot patch in the ROI."""
    area = view.region(view.hot, .43, 1, .14, .86)
    alarm = bool(view.lava())
    if not area.any():
        return '', False, False, False
    step = max(1, len(frame)//128)
    rgb = view.region(frame[::step,::step], .43, 1, .14, .86)
    r, g, b = rgb.astype(np.int16).transpose(2,0,1)
    strong = area & (b*5 < r) & (r >= 193)
    # A previous observation can support a fragment but cannot create heat.
    if not alarm:
        if recent and strong.sum() >= 5:
            return 'recent_lava', True, False, False
        return '', False, False, False
    _, _, stats, _ = cv2.connectedComponentsWithStats(area.astype('uint8'))
    _, y, w, h, n = stats[1+np.argmax(stats[1:,4])]
    # A compact upright flame differs from several disconnected plank edges.
    flame = bool(h >= 1.6*w and n < 200 and y > 0 and n >= .7*area.sum()
                 and (area & (g*2 > r)).sum() > .4*area.sum())
    muted = not strong.any() and np.median(b[area]) >= 43 and r[area].max() < 222
    used = False
    if segment is not None and (muted or flame or n < 160):
        probs = view.region(segment(frame).transpose(1,2,0), .43, 1, .14, .86)[area]
        used = True
        # Segmentation may restore a veto, never clear a strong rule alarm.
        if np.mean(probs[:,1]) >= .55:
            return 'seg_lava', True, flame, used
        flame |= bool(np.mean(probs[:,2]) >= .65)
    if muted and not recent and not flame:
        view.hot[:] = False
        return 'muted_wood', False, False, used
    return 'fire_or_lava' if flame else 'lava', True, flame, used


def sky_mask(frame, view):
    """Bright, low-texture blue connected to the upper image boundary."""
    step = max(1,len(frame)//128)
    rgb = frame[::step,::step]
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    blue = view.water & (b >= 210) & (r >= 103) & (g*5 >= b*3)
    if not blue[:5].any():
        return np.zeros_like(blue)
    kernel = np.ones((3,3),np.uint8)
    flat = cv2.morphologyEx(rgb,cv2.MORPH_GRADIENT,kernel).max(axis=2) < 22
    _, labels = cv2.connectedComponents((blue & flat).astype('uint8'))
    top = np.unique(labels[:5])
    return np.isin(labels, top[top!=0])


class TerrainReview:
    """One instance per agent. U1 calls reset at episode boundaries."""
    def __init__(self, segment=None, *, evidence_only=False):
        self.segment = segment
        self.evidence_only = evidence_only
        self.reset()

    def reset(self):
        self.last_hot = None

    def lava(self, frame):
        # No pose or state update during a queued swing.
        return self._heat(GroundView(frame), frame, False, queued=True)[1]

    def _heat(self, view, pov, recent, *, queued=False):
        label, confidence = '', 0.
        if not queued and self.evidence_only and self.segment is not None and view.lava():
            label, confidence = semantic_heat(view,pov,self.segment)
        result = heat(view,pov,None if self.evidence_only else self.segment,recent)
        return (*result, label, confidence)

    def __call__(self, pov, s, pose, previous, water_state, distance, *, rgb=True):
        view = GroundView(pov)
        last = self.last_hot
        recent = (last is not None and 0 < pose.t-last.t <= 12
                  and pose.distance(last) <= .8 and abs(pose.y-last.y) <= .5
                  and abs((pose.yaw-last.yaw+180)%360-180) <= 8
                  and abs(pose.pitch-last.pitch) <= 5)
        source, hot, flame, used, label, confidence = self._heat(view,pov,recent)
        if hot and source not in ('recent_lava','seg_fragment') and not recent:
            self.last_hot = replace(pose)
        if not hot:
            self.last_hot = None

        wide, gap, side = blue_evidence(pov,view)
        sky = sky_mask(pov,view)
        if sky.any() and s['air'] >= 300 and water_state.mode != 'water':
            view.water &= ~sky
            wide, _, _ = blue_evidence(pov,view)
            # Low sky may be missing ground. Never silently declare it safe.
            gap |= view.region(sky,.6,1,.45,.55).mean() > .12
            side |= view.region(sky,.77,1,.36,.64).mean() > .12
        terrain = finish_observation(pov,s,pose,previous,water_state,distance,
                                     view,wide,bool(gap),bool(side))
        return replace(terrain, hot=hot, heat_source=source, fire=flame,
                       temporal_heat=source=='recent_lava', sky_fraction=float(sky.mean()),
                       segmented=used or bool(label), semantic_heat=label,
                       semantic_confidence=confidence)


def semantic_heat(view, frame, segment):
    """Record the strongest class on hot pixels before the wood filter mutates the view."""
    from mc_rl.terrain_round2 import LABELS
    area = view.region(view.hot,.43,1,.14,.86)
    if not area.any():
        return '', 0.
    probs = view.region(segment(frame).transpose(1,2,0),.43,1,.14,.86)
    means = probs[area].mean(0)
    index = int(means.argmax())
    return LABELS[index], float(means[index])
