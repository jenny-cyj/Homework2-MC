"""Terrain-aware alternative to the frozen guarded day policy. Public inputs only."""
import math

import numpy as np

from mc_rl.day_guard import GuardedDayController
from mc_rl.forager import water_ahead
from mc_rl.woodland_v2 import exposed_drop
from mc_rl.woodland_v4 import WoodlandV4, angle, bearing, contact_column


def jungle_bark(pov):
    """Look for adjacent brown patches, allowing a vine across the middle."""
    n = len(pov)
    roi = pov[n*5//16:n*11//16:2, n*5//16:n*11//16:2]
    rgb = roi.reshape(6, len(roi)//6, 6, roi.shape[1]//6, 3).mean((1,3))
    r,g,b = rgb.transpose(2,0,1)
    wood = (r > 20) & (r > 1.13*g) & (r < 1.49*g) & (g > 2.05*b) & (g < 3.2*b)
    return wood.sum() >= 12 and wood[:,1:5].sum() >= 7


def shore(pov, y):
    """Look down before choosing a shaft. Reject water, low sand and submerged ground."""
    n = len(pov)
    r,g,b = pov[n//3::4,n//4:3*n//4:4].astype(np.int16).transpose(2,0,1)
    blue = (b > r+32) & (b > g+20)
    sand = (r > 100) & (abs(r-g) < 22) & (g > b+23)
    return y < 62.95 or blue.mean() > .035 or (y <= 65 and sand.mean() > .24)


class TerrainDay(GuardedDayController):
    def reset(self):
        super().reset()
        self.dry = None
        self.jungle_column = None
        self.leaf_attempts = 0
        self.last_clear = -200
        self.bank_count = self.retreat_steps = self.site_steps = 0
        self.rescues = 0
        self.stop_reason = None

    def harvest(self, pov, s):
        if self.column is not None and self.column == self.jungle_column:
            return WoodlandV4.cut(self, s)
        if abs(s['pitch']) <= 12 and self.column is None and jungle_bark(pov):
            col = contact_column(s, s['yaw'])
            if col and col not in self.finished and abs(round(s['y'])-s['y']) < .06:
                self.clear_target()
                self.column = self.jungle_column = col
                self.base_y = s['y']
                self.layer = self.empty_pairs = 0
                return WoodlandV4.cut(self, s)
            if self.previous == 'forward_jump':
                self.phase = 'settle'
                return 'sneak'
        action = super().harvest(pov, s)
        # Only cut horizontally, never remove support under the player.
        if (self.phase in ('approach','recover','detour') and abs(s['pitch']) <= 10
                and s['y'] >= 74 and s['stuck'] >= 2 and s['ticks']-self.last_clear >= 200
                and self.leaf_attempts < 4 and not self.column):
            n = len(pov)
            r,g,b = pov[n//3:2*n//3:4,n//3:2*n//3:4].mean((0,1))
            if g > 1.45*r and g > 1.65*b:
                self.last_clear = s['ticks']
                self.leaf_attempts += 1
                self.approach_from = None
                self.phase = 'clear_leaves'
                return 'chop'
        if (action == 'forward_jump' and s['y'] >= 76 and abs(s['pitch']) < 12
                and self.phase == 'explore' and not self.slow_steps and not s['stuck']):
            return 'forward'
        return action

    def decide(self, pov, s):
        if (not self.retired and s['air'] >= 292 and s['y'] >= 64
                and abs(s['y']-round(s['y'])) < .04 and abs(s['pitch']) <= 12
                and not water_ahead(pov)):
            self.dry = (s['x'],s['z'])
        if self.shaft is not None and s['air'] < 292 and not s['sealed'] and self.rescues < 2:
            # Flooded. A new hole may save the player even though the task
            # tracker continues to use the original dig anchor.
            self.shaft = self.settled = None
            self.dig_tries = self.seal_tries = 0
            self.rescues += 1
            self.retreat_steps = 5
            self.site_steps = 0
        action = super().decide(pov,s)
        if self.stage == 'hunt' and self.phase == 'bank':
            self.bank_count += 1
            self.blocks.append((s['x'],s['z'],s['yaw']))
            # Let the detour finish before outward steering can undo the turn.
            self.detour = 7
            self.no_progress = 0
            self.second_turn = None
            self.avoid = 4
            self.scan_left = 5
            if self.bank_count < 18 and s['ticks'] < 5600:
                self.water_turns = 0
                self.phase = 'bypass'
                return 'turn_right_big'
            self.retired = True
            self.stop_reason = 'bank'
        return action

    def seek_shelter(self, pov, s):
        if self.stop_reason is None:
            self.stop_reason = (self.risk_reason or ('time' if s['ticks'] >= self.RETURN_AT
                                else 'meat' if s['meat'] >= 2 else 'emergency'))
        if self.shaft is None:
            self.stage = 'site'
            self.forget()
            self.site_steps += 1
            urgent = s['life'] <= 8 or s['ticks'] >= 11700
            if self.retreat_steps and self.site_steps < 100:
                self.phase = 'inland'
                self.settled = None
                if abs(s['pitch']) > 12:
                    return 'look_level'
                self.retreat_steps -= 1
                if self.dry and self.retreat_steps >= 3:
                    dx,dz = self.dry[0]-s['x'],self.dry[1]-s['z']
                    delta = angle(bearing(dx,dz)-s['yaw'])
                    if math.hypot(dx,dz) > 2 and abs(delta)>32:
                        return 'turn_right_big' if delta>0 else 'turn_left_big'
                if (self.previous == 'forward_jump' and s['stuck'] >= 2) or (
                        s['y'] >= 63 and (water_ahead(pov) or (s['y']>=76 and exposed_drop(pov)))):
                    return 'turn_right_big'
                return 'forward_jump'
            self.phase = 'site'
            pos = s['x'],s['y'],s['z']
            still = self.settled and max(abs(a-b) for a,b in zip(pos,self.settled)) < .06
            self.settled = pos
            if s['pitch'] < 65:
                return 'look_down'
            if not still and self.site_steps < 100 and self.site_steps % 12:
                return 'sneak'
            if self.site_steps < (20 if urgent else 100) and shore(pov,s['y']):
                self.retreat_steps = 7
                self.relocations += 1
                self.phase = 'relocate'
                return 'look_level'
        self.stage = 'shelter'
        action = self.shelter(s)
        if self.phase == 'inside':
            self.stage = 'inside'
        # If an unsealed, shallow hole exhausted retries, try dry land again.
        if (action == 'sneak' and not s['sealed'] and self.shaft - s['y'] < 1.5
                and self.rescues < 2 and s['ticks'] < 11800):
            self.rescues += 1
            self.shaft = self.settled = None
            self.dig_tries = self.seal_tries = self.site_steps = 0
            self.retreat_steps = 6
            self.phase = 'escape_hole'
            return 'forward_jump'
        return action
