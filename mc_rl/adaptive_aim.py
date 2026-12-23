"""Opt-in RGB pursuit with variable horizontal slew. All rates are degrees/tick."""
from mc_rl.fast_aim import TURN_RATE, correction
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
