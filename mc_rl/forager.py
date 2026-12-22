"""Eat skill for the standalone task. Keep hunting and eating mutually exclusive."""
import math

import numpy as np

from mc_rl.features import MEAT_ITEMS
from mc_rl.hunter import Hunter
from mc_rl.tasks import TASK_INDEX
from mc_rl.woodland_v2 import exposed_drop


def water_ahead(pov):
    """Check for blue water in the lower part of the view at level pitch."""
    h, w = pov.shape[:2]
    patch = pov[h*5//8:h*7//8:4, w//4:3*w//4:4].astype(np.int16)
    r, g, b = patch.transpose(2, 0, 1)
    return ((b > r+36) & (b > g+24)).mean() > .18


class Forager(Hunter):
    def __init__(self, trunk, prey):
        super().__init__(trunk, prey)
        self.task = 'eat'
        self.task_index = TASK_INDEX[self.task]

    def reset(self):
        super().reset()
        self.run_from = None
        self.turns = self.strides = self.failed_meals = self.avoids = 0

    def decide(self, pov, s):
        if s['meat'] < 1:
            return super().decide(pov, s)
        # Never let the hunting routine switch back to the sword while eating.
        if s['air'] < 292:
            self.phase = 'surface'
            self.run_from = None
            return 'turn_right_big' if s['stuck'] >= 3 and self.previous == 'forward_jump' else 'forward_jump'
        if s['hand'] not in MEAT_ITEMS or s.get(s['hand'], 0) < 1:
            self.phase = 'hold_food'
            return 'equip_meat'
        if s['food'] < 20:
            if self.previous == 'eat':
                # A block interaction can intercept use. Change view and release.
                self.failed_meals += 1
                self.phase = 'retry_meal'
                return 'look_up' if self.failed_meals % 2 and s['pitch'] > -60 else 'turn_right_big'
            self.phase = 'consume'
            return 'eat'
        # In the eat task, move while full. This is not a survival-day policy.
        self.phase = 'exercise'
        if abs(s['pitch']) > 12:
            return 'look_level'
        if self.run_from is not None:
            x, z = self.run_from
            self.run_from = None
            if math.hypot(x-s['x'], z-s['z']) < .8:
                self.turns = 2
        if self.turns:
            self.turns -= 1
            return 'turn_right_big'
        if self.avoids >= 3:
            self.avoids = 0
            return 'forward_jump'
        if self.strides >= 4 or water_ahead(pov) or (s['y'] >= 76 and exposed_drop(pov)):
            self.avoids += 1
            self.strides = 0
            self.turns = 1
            return 'turn_right_big'
        self.avoids = 0
        self.strides += 1
        self.run_from = s['x'], s['z']
        return 'sprint_jump'
