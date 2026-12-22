"""Opt-in V1 experiment. Pause before a hunt stride and inspect the path."""
from collections import deque
import math

from mc_rl.day_guard import GuardedDayController
from mc_rl.day_safety import GroundView
from mc_rl.forager import water_ahead
from mc_rl.woodland_v2 import exposed_drop
from mc_rl.woodland_v4 import angle


def probe_reason(pov, s):
    """Request more evidence. Height alone must never veto a stride."""
    if abs(s['pitch']) > 2:
        return None
    if exposed_drop(pov):
        return 'edge'
    if s['y'] >= 67 and GroundView.detail(pov) > .28:
        return 'texture'
    if s['y'] >= 70:
        return 'height'
    return None


class ShoreDay(GuardedDayController):
    """Water steering shared by the no-probe control and V1 only."""

    def reset(self):
        super().reset()
        self.shore = None
        self.shore_log = {}

    def choose(self, observation, state):
        self.shore_log = {}
        return super().choose(observation, state)

    def navigation_stage(self):
        return self.stage == 'hunt'

    def _near_shore(self, s):
        if self.shore is None:
            return False
        x, z, start, _ = self.shore
        if math.hypot(s['x']-x, s['z']-z) >= 2 or s['ticks']-start >= 80:
            self.shore = None
            return False
        return True

    def _water_turn(self, s, suggested, source):
        # A second water view after a 60 degree turn can swap left and right.
        # Keep turning the same way until we have left this spot.
        repeat = self._near_shore(s)
        if not repeat:
            self.shore = s['x'], s['z'], s['ticks'], suggested
        turn = self.shore[3]
        self.shore_log = dict(source=source, suggested=suggested, held=repeat, turn=turn)
        self.blocks.append((s['x'], s['z'], s['yaw']))
        self.forget()
        self.phase = 'bank'
        self.avoid = max(self.avoid, 2)
        return turn

    def decide(self, pov, s):
        if self._near_shore(s):
            # Suppress only pursuit and steering back towards the old route.
            # The normal water veto, collision, ledge and emergency checks run.
            self.detour = max(self.detour, 1)
            self.avoid = max(self.avoid, 1)
        action = super().decide(pov, s)
        if not self.navigation_stage():
            self.shore = None
        elif self.phase == 'bank' and water_ahead(pov):
            # The parent also uses 'bank' for a dry drop. Leave those turns alone.
            return self._water_turn(s, GroundView(pov).turn(), 'level')
        elif action in ('forward', 'forward_jump') and s['pitch'] > 12:
            # Pursuit and pickup can advance while looking down. The inherited
            # veto only checks level strides. Require water in the path as well.
            view = GroundView(pov)
            if water_ahead(pov) and view.water_path():
                self.water_turns += 1
                if self.water_turns >= 6:
                    self.retired = True
                return self._water_turn(s, view.turn(), 'pursuit')
        return action


class LookDownDay(ShoreDay):
    """Three stationary observations, then restore the horizon and replan."""
    ANGLES = (15, 30, 45)

    def reset(self):
        super().reset()
        self.probe_log = {}
        self.origin = None
        self.last_probe = None
        self.samples = []
        self.verdict = None
        self.heights = deque(maxlen=3)

    def _interrupt(self, s):
        # Let DayController handle every transition out of normal hunting.
        below = self.hunt_height is not None and s['y'] <= self.hunt_height - 8
        return (self.retired or self.shaft is not None or self.escape or
                s['air'] < 292 or s['damage_recent'] >= 3 or
                s['life'] <= 10 or s['food'] <= 10 or s['ticks'] >= self.RETURN_AT or
                s['meat'] >= 2 or (s['meat'] and s['food'] < 20) or
                (below and s['sky'] < .5 and s['light'] <= 4))

    def _recent(self, s, reason):
        if self.last_probe is None:
            return False
        t, x, z, yaw, previous = self.last_probe
        # A new visual warning takes precedence over the altitude timer.
        if reason != 'height' and previous == 'height':
            return False
        same = math.hypot(s['x']-x, s['z']-z) < 3 and abs(angle(s['yaw']-yaw)) < 25
        return s['ticks'] - t < (96 if same else 56 if reason == 'height' else 40)

    def decide(self, pov, s):
        self.probe_log = {}
        self.heights.append(s['y'])
        if self.origin is not None:
            if self._interrupt(s):
                self.origin = None
                self.probe_log = {'event': 'abort', 'reason': 'priority'}
                return super().decide(pov, s)
            self.dark_steps = 0
            return self._observe(pov, s)

        action = super().decide(pov, s)
        if not self.navigation_stage() or action not in ('forward', 'forward_jump') or self._interrupt(s):
            return action
        reason = probe_reason(pov, s)
        if not reason or self._recent(s, reason):
            return action
        # At repeat 8 a jump can span two elevated observations. Discount
        # only the recent rise, capped to one jump, never a visual warning.
        base = s['y']
        if self.previous == 'forward_jump':
            base = max(min(self.heights), base - 1.26)
            if reason == 'height' and base < 70:
                return action
        self.origin = (base, s['yaw'])
        self.last_probe = (s['ticks'], s['x'], s['z'], s['yaw'], reason)
        self.samples = []
        self.verdict = None
        self.chase_pos = None  # A cancelled stride cannot count as a collision.
        self.phase = 'inspect'
        self.probe_log = {'event': 'start', 'reason': reason, 'proposed': action}
        return 'look_down'

    def _observe(self, pov, s):
        y, yaw = self.origin
        drift = abs(angle(s['yaw']-yaw)) > 5 or y - s['y'] > 1.6
        if self.verdict is not None:
            # One restore attempt only. Never replay the original stride blindly.
            self.origin = None
            if drift or abs(s['pitch']) > 2:
                self.verdict = 'unstable'
            if self.verdict == 'clear':
                self.probe_log = {'event': 'resume'}
                return super().decide(pov, s)
            self.probe_log = {'event': 'turn', 'reason': self.verdict}
            if self.verdict == 'water':
                # Use the actual wet frame even if the horizon is dry again.
                turn = next(v['turn'] for v in reversed(self.samples) if v['water'])
                return self._water_turn(s, turn, 'down')
            self.forget()
            self.blocks.append((s['x'], s['z'], s['yaw']))
            self.detour = 3
            self.avoid = 2
            self.phase = 'inspect_turn'
            return self.turn_away(s, 60)

        expected = self.ANGLES[len(self.samples)]
        self.phase = 'inspect'
        if drift or abs(s['pitch'] - expected) > 3:
            self.verdict = 'unstable'
            self.probe_log = {'event': 'restore', 'reason': self.verdict}
            return 'look_level'
        view = GroundView(pov)
        sample = dict(detail=float(view.detail(pov)), water=bool(view.water_path()),
                      lava=bool(view.lava()))
        if sample['water']:
            sample['turn'] = view.turn()
        self.samples.append(sample)
        self.probe_log = dict(event='sample', **sample)
        if len(self.samples) < len(self.ANGLES):
            return 'look_down'
        # Fine texture persisting near the feet is a proxy, not metric depth.
        if any(v['lava'] for v in self.samples):
            self.verdict = 'lava'
        elif any(v['water'] for v in self.samples):
            self.verdict = 'water'
        elif sum(v['detail'] > .33 for v in self.samples) >= 2:
            self.verdict = 'drop'
        else:
            self.verdict = 'clear'
        self.probe_log['verdict'] = self.verdict
        return 'look_level'
