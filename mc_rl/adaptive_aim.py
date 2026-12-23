"""Opt-in RGB pursuit with variable horizontal slew. All rates are degrees/tick."""
from mc_rl.day_navigation import MOVES
from mc_rl.fast_aim import STEP, TURN_RATE, correction
from mc_rl.graded_agent import RGBNavigation


def yaw_limit(offset):
    """Keep the fine central zone, then ramp to 4 and 8 without rate jumps."""
    x = abs(offset)
    if x <= .06:
        return TURN_RATE
    if x <= .13:
        return TURN_RATE + (4.-TURN_RATE)*(x-.06)/.07
    return min(8.,4.+4.*(x-.13)/.14)


class AdaptiveAim(RGBNavigation):
    @staticmethod
    def yaw_correction(offset):
        return correction(offset, yaw_limit(offset))

    def recovery_yaw_limit(self, box, edge, dt):
        # Only sweep fast just after losing an animal at the horizontal edge.
        # The requested angle still bounds the turn. Leave pickups unchanged.
        if self.phase!='recover_target' or dt>12:
            return TURN_RATE
        offset = box[0]-.5
        if edge and abs(offset)>.25 and dt<=6:
            return 12.
        return min(4.,yaw_limit(offset))


class BrakingAim(AdaptiveAim):
    """T2 cancels short forward pulses while keeping the tracking camera active."""

    def choose_pursuit(self, s, box):
        action = super().choose_pursuit(s, box)
        if (self.phase != 'close_in' or action not in MOVES or self.previous not in MOVES
                or not self.seen or s['ticks'] - self.seen[0] != STEP
                or s['ticks'] < self.climb_until or self.blocked or self.motion_policy.slow):
            return action

        # Only brake on expansion. A stationary or receding box still needs
        # movement. The next decision after a pause is free to advance again.
        size = max(box[2:4])
        last = max(self.seen[1][2:4])
        if size >= .125 and size >= last * (1.05 if size >= .15 else 1.17):
            self.feedback.append('brake')
            self.phase = 'track'
            self.chase_pos = self.motion_start = None
            self.motion_ticks = 0
            return 'noop'
        return action

    def recover(self, pov_or_state, s=None, action=None):
        action = super().recover(pov_or_state, s, action)
        if s is not None and self.phase == 'recover_target' and action in MOVES:
            tick, box = self.seen[:2]
            if max(box[2:4]) >= .14 and s['ticks'] - tick <= 8:
                # Do not run past a nearby animal while the detector retries.
                # Keep the original search clock, turning and pickup behavior.
                self.feedback.append('brake')
                return 'noop'
        return action
