"""Pick the trunk column using the visible edges and verify aim against RGB."""
import math

from mc_rl.woodland_v4 import angle, bearing, contact_column
from mc_rl.woodland_v5 import WoodlandV5, bark, patches, wall


def estimate_column(s, target):
    """Fit a one-block-wide vertical trunk to the visible RGB interval at level pitch."""
    u, _, w, _ = target[:4]
    left, right = u-w/2, u+w/2
    x, z = s['x'], s['z']
    best, error = None, .45
    for i in range(math.floor(x)-3, math.floor(x)+4):
        for k in range(math.floor(z)-3, math.floor(z)+4):
            dx, dz = i+.5-x, k+.5-z
            distance = math.hypot(dx, dz)
            if max(abs(dx),abs(dz)) < .79 or distance > 3.3:
                continue
            if abs(angle(bearing(dx,dz)-s['yaw'])) > 73:
                continue
            edges = [angle(bearing(dx+a, dz+b) - s['yaw'])
                     for a in (-.5,.5) for b in (-.5,.5)]
            lo = max(0, .5 + .71*math.tan(math.radians(max(-65, min(edges)))))
            hi = min(1, .5 + .71*math.tan(math.radians(min(65, max(edges)))))
            if hi < left or lo > right:
                continue
            cost = abs(left-lo) + abs(right-hi) + (.24 if left < .04 or right > .96 else .065) * (distance-.8)
            if cost < error:
                error, best = cost, (i+.5, k+.5)
    return best


def centered_bark(pov):
    n = pov.shape[0]
    patch = pov[7*n//16:9*n//16, 7*n//16:9*n//16]
    return bark(*patch.mean((0, 1)))


class WoodlandV6(WoodlandV5):
    """Use visual geometry to disambiguate corners and avoid digging at a miss."""

    def clear_target(self):
        super().clear_target()
        self.corrections = 0
        self.cleared = False

    def cut(self, s):
        if self.target is not None and self.target[2] > .24:
            candidate = estimate_column(s, self.target)
            if candidate is not None and math.hypot(candidate[0]-s['x'], candidate[1]-s['z']) <= 1.45:
                self.column = candidate
        return super().cut(s)

    def harvest(self, pov, s):
        action = super().harvest(pov, s)
        if self.phase == 'approach' and self.blocked_moves >= 2 and not self.cleared:
            if self.target is not None and self.target[4] >= .4 and not wall(pov):
                self.cleared = True
                self.approach_from = None
                self.phase = 'clear'
                return 'chop'
        if action != 'chop' or self.swing != 1:
            return action
        # A collision may be caused by leaves or a step. Follow a visible
        # trunk to the side and avoid taking out the ground below a miss.
        if self.layer == 0 and not centered_bark(pov):
            options = [b for b in patches(pov) if b[2] > .10 and b[3] > .14]
            if not options or self.corrections >= 4:
                return self.recover(s)
            u, v, w, h, _ = max(options, key=lambda b:b[-1])
            if abs(u-.5) > .105:
                self.swing = 0
                self.corrections += 1
                self.phase = 'refine'
                yaw = s['yaw'] + math.degrees(math.atan(1.4*(u-.5)))
                candidate = contact_column(s, yaw)
                if candidate and candidate != self.column:
                    self.column = candidate
                else:
                    self.column = (s['x']-math.sin(math.radians(yaw)),
                                   s['z']+math.cos(math.radians(yaw)))
                return 'turn_right' if u > .5 else 'turn_left'
        if self.layer == 1 and (wall(pov) or (self.empty_pairs and not centered_bark(pov))):
            self.layer = 2
            self.swing = 0
            self.phase = 'inspect'
            return 'look_level'
        return action
