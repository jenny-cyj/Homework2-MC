"""Harvest from RGB and player pose, using the inventory to verify each tree."""
import math
from collections import deque

from mc_rl.woodland_v3 import WoodlandV3
from mc_rl.woodland_v2 import exposed_drop


def angle(delta):
    return (delta + 180) % 360 - 180


def bearing(x, z):
    return math.degrees(math.atan2(-x, z))


def contact_column(s, heading):
    """Estimate a touched column from a blocked player's own x,z and visual bearing.

    Horizontal collision stops the player's center 0.3 blocks from a face.
    A corner may touch two faces. Reject candidates outside the view direction.
    """
    x, z = s['x'], s['z']
    best = None
    error = 43
    for i in range(math.floor(x)-1, math.floor(x)+2):
        for k in range(math.floor(z)-1, math.floor(z)+2):
            dx, dz = i + .5 - x, k + .5 - z
            if abs(max(abs(dx), abs(dz)) - .8) > .002:
                continue
            offset = abs(angle(bearing(dx, dz) - heading))
            if offset < error:
                best = (i + .5, k + .5)
                error = offset
    return best


def steer(delta):
    if abs(delta) > 8:
        return 'turn_right' if delta > 0 else 'turn_left'
    return None


class WoodlandV4(WoodlandV3):
    """Search with YOLO. After contact, keep aiming at a single column of blocks."""

    def __init__(self, weights, task, vision):
        self.vision = vision
        super().__init__(weights, task)

    def reset(self):
        super().reset()
        self.finished = deque(maxlen=8)
        self.clear_target()

    def clear_target(self):
        self.heading = None
        self.column = None
        self.near = 0
        self.missed_views = 0
        self.approach_from = None
        self.blocked_moves = 0
        self.since_log = 0
        self.swing = 0

    def recover(self, s):
        self.clear_target()
        return super().recover(s)

    def find(self, pov, s):
        best = None
        score = 0
        for u, v, w, h, conf in self.vision.candidates(pov, .10):
            if w < .028 or h < .055 or (h < .13 and conf < .25):
                continue
            yaw = s['yaw'] + math.degrees(math.atan(1.4 * (u - .5)))
            # Prefer a stable target. A close tree can temporarily fill the view.
            delta = abs(angle(yaw - self.heading)) if self.heading is not None else 0
            if delta > 40 and self.missed_views < 2:
                continue
            weight = conf * min(w, .38)**.65 * min(1, h/.3)
            weight /= 1 + delta/16 + abs(u - .5) + 1.5*abs(v - .5)
            if weight > score:
                score = weight
                best = (u, v, w, h, conf, abs(u-.5) <= w/2 and abs(v-.5) <= h/2)
        return best

    def cut(self, s):
        # The first probe is at eye level. Once a log arrives we can follow
        # the column even when the detector loses the exposed end grain.
        dx, dz = self.column[0]-s['x'], self.column[1]-s['z']
        distance = math.hypot(dx, dz)
        if distance > 1.5 or abs(s['y'] - self.base_y) > .45:
            return self.recover(s)
        if self.swing >= 2:
            self.swing = 0
            self.empty_pairs = self.empty_pairs + 1 if self.before == s['log'] else 0
            self.layer += 1
        layers = (1, 0, 2, 3, 4, 5)
        if self.layer == len(layers) or self.empty_pairs >= 2:
            self.finished.append(self.column)
            self.clear_target()
            self.phase = 'pickup'
            return 'forward'
        self.phase = 'align'
        turn = steer(angle(bearing(dx, dz) - s['yaw']))
        if turn:
            return turn
        height = layers[self.layer]
        pitch = math.degrees(math.atan2(1.62 - height - .5, distance))
        if abs(s['pitch'] - pitch) > 8:
            if abs(s['pitch']) > 30 and pitch * s['pitch'] < 0:
                return 'look_level'
            return 'look_down' if pitch > s['pitch'] else 'look_up'
        if not self.swing:
            self.before = s['log']
        self.phase = 'chop'
        self.swing += 1
        return 'chop'

    def harvest(self, pov, s):
        if self.previous == 'forward_jump' and self.phase == 'swim':
            self.clear_target()
        if self.progress != s['log']:
            self.progress = s['log']
            self.since_log = self.no_progress = self.slow_steps = 0
            self.best_distance = s['dist']
        if self.column is not None:
            return self.cut(s)
        if self.relocating or self.second_turn:
            return self.travel(pov, s)
        if abs(s['pitch']) > 10:
            self.phase = 'level'
            return 'look_level'
        if self.approach_from is not None:
            x, z = self.approach_from
            self.approach_from = None
            moved = math.hypot(s['x'] - x, s['z'] - z)
            self.blocked_moves = self.blocked_moves+1 if moved < .28 else 0
        self.since_log += 1
        if self.since_log > 36 or self.blocked_moves >= 4:
            return self.recover(s)
        self.target = self.find(pov, s)
        if self.target:
            u, v, w, h, conf, centered = self.target
            self.heading = s['yaw'] + math.degrees(math.atan(1.4 * (u - .5)))
            self.missed_views = self.scans = self.walk = 0
            self.last_xz = None
            if conf >= .25 and w >= .24 and h >= .25:
                self.near = 3
        elif self.heading is not None:
            self.missed_views += 1
            if self.missed_views > 3:
                self.clear_target()
                self.walk = 3
        if self.heading is None:
            if self.walk:
                return self.travel(pov, s)
            if self.scans >= 5:
                self.scans = 0
                self.walk = 6
                return self.travel(pov, s)
            self.scans += 1
            self.phase = 'scan'
            return 'turn_right_big'

        contact = contact_column(s, self.heading)
        if self.near and contact and abs(s['y'] - round(s['y'])) < .05:
            if contact in self.finished:
                return self.recover(s)
            self.column = contact
            self.base_y = s['y']
            self.layer = self.empty_pairs = self.swing = 0
            return self.cut(s)
        self.phase = 'aim'
        turn = steer(angle(self.heading-s['yaw']))
        if turn:
            return turn
        if not getattr(self, 'external_navigation', False) and s['y'] >= 76 and exposed_drop(pov):
            return self.recover(s)
        self.phase = 'approach'
        self.approach_from = s['x'], s['z']
        if self.near:
            self.near -= 1
        far = self.target is not None and self.target[2] < .12
        return 'forward_jump' if self.blocked_moves or far else 'forward'
