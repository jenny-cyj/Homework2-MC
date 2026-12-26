"""Local hazard checks for the daytime controller, using public RGB and pose only."""
import math

import numpy as np

from mc_rl.day_guard import GuardedDayController
from mc_rl.woodland_v2 import exposed_drop

MOVES = ('forward', 'forward_jump', 'sprint_jump')


class GroundView:
    """Small colour masks. Positions refer to the image, never world coordinates."""

    def __init__(self, pov, *, lava_rgb=False):
        # 128 samples per axis on the 512-pixel observation. Use signed arithmetic.
        step = max(1, len(pov)//128)
        r, g, b = pov[::step, ::step].astype(np.int16).transpose(2, 0, 1)
        self.water = (b > r+32) & (b > g+22)
        self.hot = (r >= 175) & (g*5 > r) & (g*4 < r*3) & (b*3 < r) & (g > b+18)
        # Keep the broad mask for steering. For small alarms, look for
        # saturated orange rather than red flowers or brown hit effects.
        self.orange = None
        if lava_rgb:
            self.orange = self.hot & (4*(g-b) >= r) & (g >= 3*b)

    def region(self, mask, top, bottom, left, right):
        h, w = mask.shape[:2]
        return mask[int(h*top):int(h*bottom), int(w*left):int(w*right)]

    def hot_blocks(self, mask):
        # Include the horizon: a lava pool is a thin orange strip before a jump.
        area = self.region(mask, .43, 1, .14, .86)
        return area[:-1,:-1] & area[1:,:-1] & area[:-1,1:] & area[1:,1:]

    def lava(self):
        blocks = self.hot_blocks(self.hot)
        if blocks.sum() < 7:
            return False
        if self.orange is None:
            return True
        # Only label candidate alarms. Count orange support inside each
        # component, so separate specks cannot validate an unrelated patch.
        import cv2
        n, labels, stats, _ = cv2.connectedComponentsWithStats(blocks.astype('uint8'))
        sizes = stats[1:, cv2.CC_STAT_AREA]
        support = np.bincount(labels[self.hot_blocks(self.orange)], minlength=n)[1:]
        # Keep broad hazards even in unusual lighting. A distant strip can
        # be only two blocks deep, so avoid a minimum height requirement.
        return bool(((sizes >= 128) | ((sizes >= 7) & (support >= 2))).any())

    def water_path(self):
        return (self.region(self.water, .59, .91, .38, .62).mean() > .11 or
                self.region(self.water, .78, 1, .32, .68).mean() > .13)

    def turn(self):
        danger = self.water.astype(float) + 4*self.hot
        left = self.region(danger, .48, 1, 0, .48).mean()
        right = self.region(danger, .48, 1, .52, 1).mean()
        return 'turn_left_big' if left+.015 < right else 'turn_right_big'

    def wet_site(self, y):
        # Only for a stationary, steep downward view. Even lateral water can flood a pit.
        return (y < 62.95 or self.water.mean() > (.018 if y <= 65 else .09)
                or self.region(self.water, .3, 1, .25, .75).mean() > .035)

    @staticmethod
    def detail(pov):
        h, w = pov.shape[:2]
        ground = pov[h*5//7:h*15//16, w*3//8:w*5//8].astype(np.int16)
        return sum((np.abs(np.diff(ground, axis=i)).sum(2)>9).mean()
                   for i in (0, 1)) / 2

    def danger(self, pov, s):
        if self.lava():
            return 'lava'
        if s['pitch'] < -12:
            return 'blind'
        if self.water_path():
            return 'water'
        if abs(s['pitch']) <= 10:
            if s['y'] >= 76 and exposed_drop(pov):
                return 'ledge'
            # Distant ground fills the lower view just before some steep descents.
            if s['y'] >= 67 and self.detail(pov) > .395:
                return 'ledge'
        return None


class SafetyDay(GuardedDayController):
    """Keep the inherited recipes, prey tracker, hard stops and air recovery."""

    def reset(self):
        super().reset()
        self.hazard = self.turn = self.block_origin = None
        self.block_count = self.risk_total = self.site_steps = self.inland = 0
        self.rescues = 0

    def decide(self, pov, s):
        self.hazard = None
        if (self.shaft is not None and not s['sealed'] and s['air'] < 292
                and self.rescues < 2 and s['ticks'] < 11000):
            self.rescues += 1
            self.shaft = self.settled = None
            self.dig_tries = self.seal_tries = 0
            self.inland = 5
        action = super().decide(pov, s)
        if self.external_navigation:
            return action
        if self.stage == 'wood' and action in MOVES:
            view = GroundView(pov)
            if view.lava():
                self.hazard = 'lava'
                self.clear_target()
                self.relocating = self.detour = 4
                self.phase = 'avoid_lava'
                return view.turn()
        if self.stage != 'hunt':
            return action
        # The parent can already have rejected the move. Do not let its outward
        # steering point back at that same bank on the next decision.
        bank = self.phase == 'bank'
        if not bank and action not in MOVES:
            return action
        view = GroundView(pov)
        danger = view.danger(pov,s)
        if not danger and not bank:
            return action
        if danger == 'blind':
            self.phase = 'check_ground'
            return 'look_level'
        self.hazard = danger or 'bank_edge'
        self.water_turns = 0
        self.forget()
        self.blocks.append((s['x'],s['z'],s['yaw']))
        # Commit to one turn direction until there is actual displacement.
        pos = s['x'], s['z']
        if self.block_origin is None or math.dist(pos,self.block_origin) >= 2:
            self.block_origin = pos
            self.turn = view.turn()
            self.block_count = 0
        self.block_count += 1
        self.risk_total += 1
        self.phase = 'avoid_' + self.hazard
        self.second_turn = self.last_xz = None
        self.detour, self.avoid, self.scan_left = 9, 4, 4
        self.no_progress = self.slow_steps = 0
        if self.block_count >= 6 or self.risk_total >= 14 or s['ticks'] >= 5600:
            self.retired = True
            self.risk_reason = 'no_safe_path'
        return self.turn

    def seek_shelter(self, pov, s):
        if self.shaft is not None:
            return super().seek_shelter(pov,s)
        self.stage = 'site'
        self.forget()
        self.site_steps += 1
        view = GroundView(pov)
        if self.inland:
            self.phase = 'inland'
            self.settled = None
            if abs(s['pitch']) > 12:
                return 'look_level'
            self.inland -= 1
            self.hazard = view.danger(pov,s)
            if self.hazard == 'lava' or (self.hazard and s['y'] >= 63):
                return self.turn or view.turn()
            if self.previous == 'forward_jump' and s['stuck'] >= 2:
                return 'turn_right_big'
            return 'forward_jump'
        self.phase = 'site'
        pos = s['x'],s['y'],s['z']
        still = self.settled and max(abs(a-b) for a,b in zip(pos,self.settled)) < .06
        self.settled = pos
        if s['pitch'] < 65:
            return 'look_down'
        if not still and self.site_steps < 90:
            return 'sneak'
        if view.lava() or view.wet_site(s['y']):
            self.hazard = 'lava' if view.lava() else 'wet_site'
            if self.relocations >= 5 or s['ticks'] >= 11600:
                # Do not bore into a known pool just because retries ran out.
                self.phase = 'hold_site'
                return 'sneak'
            self.relocations += 1
            self.inland = 6
            self.turn = view.turn()
            self.phase = 'relocate'
            return self.turn
        self.stage = 'shelter'
        return self.shelter(s)
