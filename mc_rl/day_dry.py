"""Second follow-up: check the full downward view and leave the waterline."""
import math

import numpy as np

from mc_rl.day_grace import GraceDay
from mc_rl.forager import water_ahead
from mc_rl.woodland_v4 import angle, bearing


def wet_edge(pov, y):
    if y < 63.95:
        return True
    r,g,b = pov[::4,::4].astype(np.int16).transpose(2,0,1)
    return y <= 65 and ((b > r+32) & (b > g+20)).mean() > .035


class DryDay(GraceDay):
    def reset(self):
        super().reset()
        self.edge_checks = self.inland_left = 0
        self.inland_pos = None

    def seek_shelter(self, pov, s):
        if self.shaft is None and s['ticks'] < 11200 and s['life'] > 8 and self.edge_checks < 12:
            self.stage = 'site'
            if self.inland_left:
                self.phase = 'inland'
                self.settled = None
                if abs(s['pitch']) > 12:
                    return 'look_level'
                self.inland_left -= 1
                if self.dry and self.inland_left >= 5:
                    dx,dz = self.dry[0]-s['x'], self.dry[1]-s['z']
                    delta = angle(bearing(dx,dz)-s['yaw'])
                    if math.hypot(dx,dz) > 2 and abs(delta)>32:
                        return 'turn_right_big' if delta>0 else 'turn_left_big'
                blocked = self.inland_pos and math.hypot(
                    s['x']-self.inland_pos[0],s['z']-self.inland_pos[1]) < .3
                self.inland_pos = None
                if blocked or (s['y']>=63 and water_ahead(pov)):
                    return 'turn_right_big'
                self.inland_pos = (s['x'],s['z'])
                return 'forward_jump'
            if s['pitch'] >= 65 and wet_edge(pov,s['y']):
                self.edge_checks += 1
                self.inland_left = 9
                self.inland_pos = None
                self.retreat_steps = 0
                self.site_steps = 0
                self.relocations += 1
                self.phase = 'relocate'
                return 'look_level'
        return super().seek_shelter(pov,s)
