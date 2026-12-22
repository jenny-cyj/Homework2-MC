"""Remember rejected approaches across intervening scans and collision turns."""
from collections import deque
import math

from mc_rl.day_safety import SafetyDay
from mc_rl.woodland_v4 import angle


def same_approach(prev, current):
    return (0 < current['ticks'] - prev['ticks'] <= 160
            and math.hypot(current['x']-prev['x'], current['z']-prev['z']) < 1.5
            and abs(current['y']-prev['y']) < 1.5
            and abs(angle(current['yaw']-prev['yaw'])) < 20)


class MemoryDay(SafetyDay):
    def reset(self):
        super().reset()
        self.rejected_paths = deque(maxlen=14)

    def decide(self, pov, s):
        action = super().decide(pov,s)
        if self.stage != 'hunt' or not self.hazard or self.retired:
            return action
        previous = [p for p in self.rejected_paths if same_approach(p,s)]
        self.rejected_paths.append({k:s[k] for k in ('ticks','x','y','z','yaw')})
        if not previous:
            return action
        # A sweep brought us back to a known bad heading. Try the other side
        # without another survey or prey lock until the short detour is over.
        if len(previous) == 1:
            self.phase = 'other_bank_direction'
            self.turn = 'turn_left_big' if action == 'turn_right_big' else 'turn_right_big'
            self.avoid = 6
            self.scan_left = self.roam = 0
            return self.turn
        self.retired = True
        self.phase = self.risk_reason = 'repeated_path'
        return action
