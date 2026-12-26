"""Route four hunting skill. Only RGB, inventory, avatar pose and action memory."""
import math

from mc_rl.woodland_v4 import angle
from mc_rl.woodland_v6 import WoodlandV6


def prey_size_ok(w, h, small=False):
    if small is True:
        return min(w,h) >= 8/512 and max(w,h) >= 10/512
    return min(w,h) >= .018 and max(w,h) >= .04


def choose_prey(boxes, yaw, heading, *, small=False):
    """Prefer nearby animals and keep a world-space bearing across short turns."""
    best, score = None, 0
    for u, v, w, h, confidence in boxes:
        if not prey_size_ok(w,h,small):
            continue
        if confidence < (.30 if heading is None else .17):
            continue
        direction = yaw + math.degrees(math.atan(1.4 * (u - .5)))
        change = abs(angle(direction - heading)) if heading is not None else 0
        value = confidence * min(.38, math.sqrt(w*h))
        value /= 1 + 2*abs(u-.5) + abs(v-.5) + (change/14)**2
        if value > score:
            best, score = (u, v, w, h, confidence, direction), value
    return best


class Hunter(WoodlandV6):
    def __init__(self, trunk, prey):
        self.prey = prey
        super().__init__(trunk, 'hunt')

    def reset(self):
        super().reset()
        self.hunting = False
        self.scan_left = 6
        self.roam = 0
        self.avoid = 0
        self.last_meat = 0
        self.forget()

    def forget(self):
        self.bearing = None
        self.misses = self.tracking = self.strikes = self.pickup = 0
        self.chase_pos = None
        self.blocked = 0

    def decide(self, pov, s):
        if not self.hunting:
            if not s['wooden_sword'] and self.recipe_tries < 36 and (
                    s['ticks'] < 2000 or self.best_logs >= 3 or s['log'] >= 3):
                return super().decide(pov, s)
            # Keep time to try hunting bare-handed if materials never appeared.
            self.hunting = True
            self.last_xz = None
            self.best_distance = s['dist']
            self.no_progress = self.detour = self.slow_steps = 0
            self.second_turn = None
        if s['air'] < 292:
            self.forget()
            return self.explore(pov, s)
        if s['wooden_sword'] and s['hand'] != 'wooden_sword':
            self.phase = 'arm'
            return 'equip_sword'
        if s['meat'] > self.last_meat:
            self.last_meat = s['meat']
            self.forget()
            self.scan_left = 6
        if self.avoid:
            self.avoid -= 1
            return self.travel(pov, s)
        if self.chase_pos is not None:
            x, z = self.chase_pos
            self.blocked = self.blocked + 1 if math.hypot(s['x']-x, s['z']-z) < .35 else 0
            self.chase_pos = None
        if self.tracking >= 30 or self.blocked >= 4:
            self.forget()
            self.phase = 'disengage'
            self.avoid = 5
            self.scan_left = 5
            return self.turn_away(s, 60)
        box = choose_prey(self.prey.candidates(pov, .16), s['yaw'], self.bearing,
                          small=getattr(self.prey,'small_prey',False))
        if box is not None:
            self.target = box
            self.bearing = box[-1]
            self.misses = 0
            self.tracking += 1
            return self.chase(s, box)
        if self.bearing is not None:
            self.misses += 1
            if self.pickup:
                self.pickup -= 1
                self.phase = 'collect'
                return 'forward_jump' if self.blocked else 'forward'
            if self.misses == 1:
                self.phase = 'pursue'
                return 'forward_jump'
            if self.misses == 2 and abs(s['pitch']) > 12:
                self.phase = 'reacquire'
                return 'look_level'
            self.forget()
            self.scan_left = 6
        if abs(s['pitch']) > 12:
            self.phase = 'level'
            return 'look_level'
        if self.scan_left:
            self.phase = 'survey'
            self.scan_left -= 1
            self.roam = 0
            return 'turn_right_big'
        self.roam += 1
        if self.roam >= 16:
            self.scan_left = 6
        return self.explore(pov, s)

    def chase(self, s, box):
        u, v, w, h, _, _ = box
        dx, dy = u-.5, v-.5
        self.phase = 'track'
        if abs(dx) > max(.096, .34*w):
            return 'turn_right' if dx > 0 else 'turn_left'
        close = max(w,h) >= .20 or (s['pitch'] >= 14 and max(w,h) >= .125)
        if (close or abs(dy) > .24) and abs(dy) > max(.096, .35*h):
            if dy > 0 and s['pitch'] < 75:
                return 'look_down'
            if dy < 0 and s['pitch'] > -60:
                return 'look_up'
        centered = abs(dx) <= w*.50+.025 and abs(dy) <= h*.50+.025
        if close and centered and self.strikes < 2:
            self.phase = 'strike'
            self.strikes += 1
            self.pickup = 3
            return 'attack'
        self.strikes = 0
        self.phase = 'close_in'
        self.chase_pos = s['x'], s['z']
        return 'forward_jump' if self.blocked or max(w,h) < .12 else 'forward'
