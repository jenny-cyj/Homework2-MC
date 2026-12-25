"""N2: hazard severity is independent of the skill and of lock management."""
import math
from collections import deque
from functools import partial

from mc_rl.day_navigation import MOVES, Step, stuck_reason
from mc_rl.focus import FocusedAim
from mc_rl.navigation_agent import TimedNavigation
from mc_rl.rule_motion import Stride
from mc_rl.terrain_observation import observe


def grade(terrain, pose):
    if terrain.hot:
        return 'emergency', 'lava'
    if terrain.mode == 'water':
        return 'emergency', 'swim'
    if pose.pitch < -12 or pose.pitch > 60:
        return 'block', 'blind'
    if terrain.path or terrain.wide or terrain.landing > .10:
        return 'block', 'water'
    if terrain.open_below:
        return 'block', 'ledge'
    if abs(pose.pitch) <= 12:
        if terrain.edge or (pose.y >= 67 and terrain.detail > .395):
            return 'block', 'ledge'
        if pose.y >= 67 and terrain.detail > .28:
            return 'caution', 'texture'
        if pose.y >= 70:
            return 'caution', 'height'
    if terrain.open_side:
        return 'caution', 'side_edge'
    return 'clear', None


class GradedAgent(TimedNavigation):
    external_navigation = True
    sensor = staticmethod(observe)
    depth_gate = None

    def reset(self):
        super().reset()
        if self.depth_gate is not None:
            self.depth_gate.reset()
        self.yielding = self.shift = None
        self.rechecks = deque(maxlen=3)

    def decide(self, pov, s):
        self.nav_log, self.probe_log = {}, {}
        self.shift = None
        priority = self._interrupt(s)
        if priority or not self.navigation_active():
            self.rescue = self.yielding = None
            self.trail.clear()
            if s['air'] < 292:
                self.water_state.mode = 'water'
                self.water_state.water_floor = math.floor(s['y'])
            # Preserve survival, crafting and shelter logic. Even a transition
            # into a new skill must have its first stride checked.
            action = FocusedAim.decide(self, pov, s)
            if not self.navigation_stage() or action not in MOVES:
                if self.stage == 'surface' or self.risk_reason in ('damage','dark_descent'):
                    self.nav_log.update(level='emergency', reason=self.risk_reason or 'air')
                return action
        else:
            action = None

        p = Step.here(s)
        last = self.trail[-1] if self.trail else None
        terrain = self.sensor(pov, s, p, last, self.water_state, self._range(self.motion(p,last)))
        p.swimming = terrain.mode == 'water'
        p.score, p.side_lanes = terrain.score, terrain.lanes
        level, reason = grade(terrain, p)
        self.nav_log.update(mode=terrain.mode, level=level, risk=reason,
                            landing=round(terrain.landing,3), detail=round(terrain.detail,3))
        if terrain.hot:
            self.rescue = None
            action = self._divert(s, terrain, 'lava')
        else:
            if self.rescue is None and not priority:
                if p.swimming:
                    self._start(p, 'swim')
                elif p.t >= self.retry_at and self.lock is None:
                    stuck = stuck_reason(self.trail, p, self.min_move_ticks)
                    if stuck:
                        self._start(p, stuck)
            if self.rescue is not None:
                self.dark_steps = 0
                action = self._escape_observed(p, terrain.hot, terrain.wide or terrain.path,
                                               terrain.escape_wet)
                if action in MOVES and not p.swimming and reason == 'ledge':
                    action = self._retry(p)
                self._cancel_stride()
            else:
                if action is None:
                    if self._near_shore(s):
                        self.detour, self.avoid = max(1,self.detour), max(1,self.avoid)
                    # Skip legacy wrappers. Their vetoes abandon the target before
                    # the arbiter sees whether the proposal even involves motion.
                    action = FocusedAim.decide(self, pov, s)
                if self.navigation_stage() and action in MOVES:
                    self.nav_log['proposed'] = action
                    if self.depth_gate is not None:
                        check = self.depth_gate.check(pov, p, action, level, reason)
                        self.nav_log['depth'] = check
                        if check.get('verdict') == 'block':
                            level, reason = 'block', 'ledge'
                        elif check.get('verdict') == 'inspect':
                            self._cancel_stride()
                            self.phase = 'check_ground'
                            action = 'look_down'
                    if action in MOVES:
                        action = self._arbitrate(s, p, action, terrain, level, reason)

        if self.navigation_stage():
            p.phase, p.action = self.phase, action
            self.trail.append(p)
        return action

    def _arbitrate(self, s, p, action, terrain, level, reason):
        self.goal = self._goal(action, s)
        if level in ('block','emergency'):
            if reason == 'blind':
                self.rechecks.append(p)
                if (len(self.rechecks)==3 and p.t-self.rechecks[0].t <= 96
                        and p.distance(self.rechecks[0]) < .5):
                    self.rechecks.clear()
                    return self._divert(s,terrain,'pitch_loop')
                self._cancel_stride()
                self.phase = 'check_ground'
                self.rise_until = p.t+16
                return 'look_level'
            return self._yield_or_turn(s,p,terrain,reason)

        if self.goal is None:
            self.stride = Stride(action)
        else:
            self.stride = self.motion_policy.propose(
                self.goal, s, terrain.clear, lambda: 'turn_'+terrain.clearer+'_big')
        if self.stride.action not in MOVES:
            return self._yield_or_turn(s,p,terrain,self.stride.reason)
        if level == 'caution' and self.stride.reason not in ('step','flank','rise'):
            self.stride = Stride('forward',reason='slow')
        self.side = self.stride.side
        return self.stride.action

    def _yield_or_turn(self, s, p, terrain, reason):
        # Try a bounded lateral correction. Never substitute a diagonal with
        # forward velocity for a blocked stride. A ledge allows waiting only.
        if self.lock is not None:
            if self.yielding is None or self.yielding[0] != self.lock:
                self.yielding = self.lock, p.t, terrain.clearer
            _, start, preferred = self.yielding
            if p.t-start < 8:
                self._cancel_stride()
                self.hazard = reason
                self.phase = 'yield_path'
                if reason != 'ledge' and abs(p.pitch) <= 10:
                    other = 'left' if preferred=='right' else 'right'
                    self.shift = next((d for d in (preferred,other) if terrain.clear(d)), None)
                self.nav_log.update(event='yield', side=self.shift)
                self.feedback.append('hold_lock')
                return 'noop'
        return self._divert(s,terrain,reason)

    def _divert(self, s, terrain, reason):
        self.yielding = None
        self._cancel_stride()
        self.hazard = reason
        self.nav_log.update(event='divert', reason=reason)
        if self.stage == 'wood':
            self.clear_target()
            self.relocating = 3
        turn = 'turn_'+terrain.clearer+'_big'
        if reason == 'water':
            return self._water_turn(s,turn,'graded')
        self.forget()
        self.avoid = self.detour = 3
        self.phase = 'avoid_lava' if reason=='lava' else 'detour'
        return turn

    def _emit(self, steps, repeat):
        commands = super()._emit(steps,repeat)
        if self.phase == 'yield_path':
            self.mem.ticks -= len(commands)-2
            commands = commands[:2]
            if self.shift:
                commands = [dict(c, **{self.shift:1}) for c in commands]
        return commands


class RGBNavigation(GradedAgent):
    """N2 control with the experimental RGB water and sky distinction."""
    sensor = staticmethod(partial(observe, rgb=True))
