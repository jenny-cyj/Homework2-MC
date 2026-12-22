"""Local motion from a skill's egocentric goal. No world map or actor IDs."""
from dataclasses import dataclass
import math

from mc_rl.day_safety import GroundView
from mc_rl.side_path import side_clear
from mc_rl.woodland_v4 import angle


@dataclass(frozen=True)
class Goal:
    skill: str                   # explore, wood, chase, pickup, recover
    offset: float = 0.           # signed fraction of the camera width
    far: bool = False
    elevated: bool = False
    lock: int = None


@dataclass(frozen=True)
class Stride:
    action: str
    side: str = None
    reason: str = ''


class RuleMotion:
    """Compare *executed* strides over eight ticks, including two-tick pursuit."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.key = self.origin = self.diagonal = None
        self.slow = self.until = 0

    def plan(self, goal, pov, s):
        key = (goal.skill, goal.lock)
        x,z,t = s['x'],s['z'],s['ticks']
        if self.key != key:
            self.reset()
        if self.origin:
            a,b,start,yaw = self.origin
            if t-start > 14 or abs(angle(s['yaw']-yaw)) > 40:
                self.reset()
            elif t-start >= 8:
                limit = .60 if goal.skill == 'pickup' else .35
                self.slow = self.slow+1 if math.hypot(x-a,z-b) < limit else 0
                self.origin = None
        self.key = key
        view = GroundView(pov)
        danger = view.danger(pov,s)
        if danger:
            return Stride('look_level' if danger=='blind' else view.turn(), reason=danger)
        if self.slow >= 3:
            return Stride('turn_left_big' if goal.offset < 0 else 'turn_right_big', reason='blocked')
        if self.slow >= 2 and not self.diagonal and abs(s['pitch']) <= 12:
            self.diagonal = 'left' if goal.offset < 0 else 'right'
            self.until = t+8
        if self.diagonal and t < self.until and abs(s['pitch']) <= 12:
            mid = pov.shape[1]//2
            for side in (self.diagonal, 'right' if self.diagonal=='left' else 'left'):
                sector = pov[:,:mid] if side=='left' else pov[:,mid:]
                if side_clear(sector,s):
                    self.diagonal = side
                    return Stride('forward_jump',side,'flank')
            return Stride(view.turn(), reason='unsafe_side')
        if self.slow:
            return Stride('forward_jump',reason='step')
        if goal.elevated or goal.far:
            return Stride('forward_jump',reason='rise' if goal.elevated else 'advance')
        return Stride('forward',reason='walk')

    def executed(self, s, allowed):
        if not allowed:
            self.reset()
        elif self.origin is None:
            self.origin = s['x'],s['z'],s['ticks'],s['yaw']
