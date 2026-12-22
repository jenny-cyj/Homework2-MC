"""Refine V4's approach using RGB patches and reject false wall contacts."""
import math

import cv2
import numpy as np

from mc_rl.agents import MacroAgent
from mc_rl.woodland_v4 import WoodlandV4, angle


def bark(r, g, b):
    # Mean colour ratios of bark patches in the training views.
    a, c = r / np.maximum(g, 1), g / np.maximum(b, 1)
    oak = (abs(a-1.26) < .065) & (abs(c-1.64) < .13)
    spruce = (abs(a-1.59) < .15) & (abs(c-2.35) < .50)
    acacia = (abs(a-1.06) < .035) & (abs(c-1.113) < .055)
    birch = (abs(a-1) < .012) & (abs(c-1.026) < .015) & (g > 58)
    return (oak | spruce | acacia | birch) & (r > 12)


def patches(pov):
    size = 160
    thumb = cv2.resize(pov, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb = cv2.blur(thumb, (7, 11))
    mask = bark(*cv2.split(rgb)).astype(np.uint8)
    _, _, regions, _ = cv2.connectedComponentsWithStats(mask)
    found = []
    for x, y, w, h, area in regions[1:].tolist():
        if w < 4 or h < 8 or area < 44 or area < .42*w*h or w > 2*h:
            continue
        if thumb[y:y+h,x:x+w,0].std() < 3:
            continue
        found.append(((x+w*.5)/size, (y+h*.5)/size, w/size, h/size, area/(size*size)))
    return found


def wall(pov):
    """Reject dirt and neutral grey stone at the crosshair, allowing white birch."""
    n = pov.shape[0]
    patch = pov[n//3:2*n//3, n//3:2*n//3]
    r, g, b = patch.mean((0, 1))
    return (1.33*g < r < 1.48*g and 1.32*b < g < 1.56*b) or (
        abs(r-g) < .5 and abs(g-b) < .5 and g > 5)


class WoodlandV5(WoodlandV4):
    def __init__(self, vision, task='survive_day'):
        self.task = task
        self.vision = vision
        # V5 uses the YOLO adapter and RGB only, no separate CNN weights.
        MacroAgent.__init__(self, task, pov_size=512)

    def find(self, pov, s):
        rgb = patches(pov)
        # Keep YOLO for small / occluded / unfamiliar trunks. Patch geometry
        # is particularly useful when only part of a trunk fits on screen.
        boxes = self.vision.candidates(pov, .10)
        choices = []
        for u, v, w, h, conf in boxes:
            if w < .028 or h < .055 or (h < .13 and conf < .25):
                continue
            if w > .26 and not rgb and wall(pov):
                continue
            choices.append((u, v, w, h, conf))
        for u, v, w, h, _ in rgb:
            if h < .095 and w < .12:
                continue
            support = any(abs(u-x) < max(a, w)*.6 and abs(y-v) < max(b, h)*.6
                          for x, y, a, b, _ in boxes)
            choices.append((u, v, w, h, .96 if support else .58))

        best = None
        score = 0
        for u, v, w, h, conf in choices:
            yaw = s['yaw'] + math.degrees(math.atan(1.4 * (u-.5)))
            delta = abs(angle(yaw - self.heading)) if self.heading is not None else 0
            if delta > 40 and self.missed_views < 2:
                continue
            weight = conf * min(.45, w)**.65 * min(1, h/.3)
            weight /= 1 + (delta/10)**2 + abs(u-.5) + 1.5*abs(v-.5)
            if weight > score:
                score = weight
                best = (u, v, w, h, conf, abs(u-.5) <= w/2 and abs(v-.5) <= h/2)
        return best

    def harvest(self, pov, s):
        if self.column is not None and not self.layer and self.swing:
            if s['dirt'] > self.initial_dirt and s['log'] == self.before:
                return self.recover(s)
        action = super().harvest(pov, s)
        if action == 'chop' and self.layer == 0 and self.swing == 1:
            if wall(pov):
                return self.recover(s)
            self.initial_dirt = s['dirt']
        # A 15 degree turn can make two neighboring trunks exchange priority.
        # Break the cycle by stepping forward on low ground.
        if self.phase == 'aim' and (self.previous, action) in (
                ('turn_right', 'turn_left'), ('turn_left', 'turn_right')):
            if s['y'] >= 76:
                return self.recover(s)
            self.phase = 'approach'
            self.approach_from = s['x'], s['z']
            return 'forward'
        return action
