"""Torch specialist. Only public RGB, player state and inventory feedback."""
import math

import cv2
import numpy as np

from mc_rl.day_safety import GroundView
from mc_rl.woodland_v4 import angle, steer
from mc_rl.woodland_v6 import WoodlandV6


def mineral_boxes(pov):
    """Candidate patches (kind, xyxy in source pixels, rule score). No depth inference."""
    h, w = pov.shape[:2]
    small = cv2.resize(pov, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray = small.mean(axis=2)
    rock = (np.ptp(small, axis=2) <= 3 + .055 * gray) & (gray > 7) & (gray < 172)
    # Look for repeated dark inclusions inside a neutral textured surface.
    boxes = []
    for size in (16, 32):
        for y in range(16, 121-size, size//2):
            for x in range(8, 121-size, size//2):
                if rock[y:y+size, x:x+size].mean() < .91:
                    continue
                tile = gray[y:y+size, x:x+size]
                mean = tile.mean()
                if mean < 11 or tile.std() < max(.9, .036*mean):
                    continue
                dark = tile < .61*mean
                frac = dark.mean()
                ore = .055 < frac < .38 and all(np.any(dark != np.roll(dark, 1, axis=i)) for i in (0, 1))
                quality = .8 - math.hypot(x+size/2-64, y+size/2-64)/128 + size/256
                coords = (x*w//128, y*h//128, (x+size)*w//128, (y+size)*h//128)
                boxes.append(('coal_ore' if ore else 'stone', coords, quality))
    return boxes


def aim(s, pitch):
    if abs(s['pitch']-pitch) <= 8:
        return None
    if pitch == 0:
        return 'look_level'
    return 'look_down' if s['pitch'] < pitch else 'look_up'


class Mining(WoodlandV6):
    """Natural-spawn specialist. Supply a callable returning mineral_boxes format."""
    def __init__(self, vision, minerals=mineral_boxes):
        self.minerals = minerals
        super().__init__(vision, 'torch')

    def reset(self):
        super().reset()
        self.scan = 0
        self.start_y = None
        self.route = None
        self.queue_mine = []
        self.origin = None
        self.blocked = 0
        self.last_yield = 0
        self.material = None
        self.reason = ''
        self.lit = False
        self.torches = 0
        self.places = 0
        self.candidate = None
        self.chase = 0
        self.cooldown = 0
        self.last_life = 20
        self.failures = 0
        self.recipe_steps = 0

    def decide(self, pov, s):
        self.candidate = None
        if self.previous == 'place_torch' and s['torch'] < self.torches:
            self.lit = True
        self.torches = s['torch']
        damaged = s['life'] < self.last_life
        self.last_life = s['life']
        if s['air'] < 292 or self.escape:
            self.queue_mine.clear()
            return super().decide(pov, s)
        if self.start_y is None and not s['wooden_pickaxe']:
            return super().decide(pov, s)
        if self.start_y is None:
            self.start_y = s['y']
            self.last_yield = s['ticks']
        self.phase = 'craft_light'
        if not self.lit and (s['torch'] or s['coal']):
            self.queue_mine.clear()
            self.recipe_steps += 1
            if self.recipe_steps > 18:
                self.phase = 'stop'
                self.reason = 'recipe_timeout'
                return 'sneak'
        if not self.lit and s['torch']:
            if self.places >= 6:
                self.reason = 'placement_failed'
            elif self.previous == 'place_torch':
                return 'turn_right_big'
            else:
                self.places += 1
                return 'place_torch'
        if s['coal'] and not self.lit and not s['torch']:
            if s['stick']:
                return 'craft_torch'
            if s['planks'] >= 2:
                return 'craft_stick'
            if s['log']:
                return 'craft_planks'
            self.reason = 'no_sticks'
        if not s['wooden_pickaxe']:
            self.reason = 'pickaxe_broken'
        if s['life'] <= 12:
            self.reason = 'low_health'
        if self.reason:
            self.phase = 'stop'
            return 'sneak'
        if s['hand'] != 'wooden_pickaxe':
            self.phase = 'equip'
            return 'equip_pickaxe'
        view = GroundView(pov)
        if view.lava() or view.water_path() or damaged:
            self.failures += 1
            if self.failures >= 12:
                self.phase = 'stop'
                self.reason = 'no_safe_route'
                return 'sneak'
            self.phase = 'avoid'
            self.queue_mine.clear()
            self.route = None
            # Resume from the new heading instead of scanning back into the hazard.
            self.scan = 6
            self.chase = 0
            return view.turn()
        materials = (s['coal'], s['cobblestone'], s['dirt'])
        if self.material != materials:
            self.failures = 0
            self.material = materials
            self.last_yield = s['ticks']
        if self.queue_mine:
            return self.advance(s)
        if self.route is None and not self.chase:
            self.phase = 'survey'
            level = aim(s, 0)
            if level:
                return level
        if s['ticks'] >= self.cooldown and (self.route is None or self.chase or self.blocked == 0):
            boxes = self.minerals(pov)
            options = [b for b in boxes if b[0] == 'coal_ore' or
                       (self.route is None and not s['cobblestone'] and b[0] == 'stone')]
            if options:
                self.candidate = max(options, key=lambda b: (b[0] == 'coal_ore', b[2]))
                action = self.pursue(pov, s, view)
                if action:
                    return action
            elif self.chase:
                self.chase = 0
                self.cooldown = s['ticks'] + 80
                if self.previous == 'chop' and not view.danger(pov, s) and s['pitch'] < 50:
                    self.phase = 'collect'
                    return 'forward'
        if self.route is None:
            if self.scan < 6:
                self.scan += 1
                return 'turn_right_big'
            self.route = round(s['yaw']/90)*90
        turn = steer(angle(self.route-s['yaw']))
        if turn:
            self.phase = 'align'
            return turn
        return self.excavate(s)

    def pursue(self, pov, s, view):
        self.phase = 'target'
        self.chase += 1
        if self.chase > 10:
            self.chase = 0
            self.cooldown = s['ticks']+360
            return None
        _, (x1,y1,x2,y2), _ = self.candidate
        u = (x1+x2)/(2*pov.shape[1])
        v = (y1+y2)/(2*pov.shape[0])
        self.target = (u, v, (x2-x1)/pov.shape[1], (y2-y1)/pov.shape[0])
        if abs(u-.5) > .115:
            return 'turn_right' if u > .5 else 'turn_left'
        if v > .615 and s['pitch'] < 49:
            return 'look_down'
        if v < .385 and s['pitch'] > -7:
            return 'look_up'
        if self.previous == 'chop' and not view.danger(pov, s):
            return 'forward'
        return 'chop'

    def excavate(self, s):
        # One forward column at a time. Clear the head/feet when blocked,
        # then cut a stair ahead, never point a vertical dig at our own floor.
        if self.origin is not None:
            dx = math.hypot(s['x']-self.origin[0], s['z']-self.origin[1])
            self.blocked = self.blocked + 1 if dx < .26 else 0
            self.origin = None
        if self.blocked >= 4 or s['ticks']-self.last_yield > 600:
            self.route += 90
            self.blocked = self.chase = 0
            self.last_yield = s['ticks']
            self.phase = 'reroute'
            return 'turn_right_big'
        # Distance along a cardinal heading to the next block face.
        axis = int(self.route//90) % 4
        pos = (s['z'], -s['x'], -s['z'], s['x'])[axis]
        gap = 1 - pos % 1
        depth = self.start_y - s['y']
        if self.blocked:
            foot = math.degrees(math.atan2(1.12, gap))
            self.queue_mine = [0, min(75, foot), 'forward']
        elif depth < 6 and (not s['cobblestone'] or depth < 3):
            self.queue_mine = [45 if gap > .76 else 60, 'forward']
        else:
            self.queue_mine = [0, 30, 'forward']
        return self.advance(s)

    def advance(self, s):
        step = self.queue_mine[0]
        if step == 'forward':
            self.queue_mine.pop(0)
            self.phase = 'collect'
            self.origin = (s['x'], s['z'])
            return 'forward'
        self.phase = 'cut'
        turn = aim(s, step)
        if turn:
            return turn
        self.queue_mine.pop(0)
        return 'chop'
