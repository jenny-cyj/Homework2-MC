"""N1 rule navigation. The only learned components are the two RGB detectors."""
from collections import deque
import math
from pathlib import Path

import numpy as np

from mc_rl.day_guard import GuardedDayController
from mc_rl.day_navigation import NavigationDay, MOVES
from mc_rl.day_vision import DayVision
from mc_rl.fast_aim import FastAim
from mc_rl.focus import FocusedAim
from mc_rl.forager import water_ahead
from mc_rl.prey_guard import GuardedPrey
from mc_rl.rule_motion import Goal, RuleMotion
from mc_rl.side_path import SidePathAim
from mc_rl.woodland_v4 import WoodlandV4


class RuleAgent(FocusedAim):
    """Skills keep their target, aim and timing. All normal strides use one policy."""
    def reset(self):
        super().reset()
        self.motion_policy = RuleMotion()
        self.ground_checks = deque(maxlen=3)
        self.goal = self.stride = None

    def forget(self):
        super().forget()
        self.ground_checks = deque(maxlen=3)

    def recover(self, pov_or_state, s=None, action=None):
        # WoodlandV4.recover(state) and FeedbackAim.recover(pov,state,action)
        # have different signatures in the archived H5 inheritance chain.
        if s is None:
            return WoodlandV4.recover(self, pov_or_state)
        return super().recover(pov_or_state, s, action)

    def choose_pursuit(self, s, box):
        # Keep H5's bounded, level-camera window. Move choice belongs to RuleMotion.
        if (s['ticks'] < self.climb_until and abs(s['pitch']) <= 10 and
                abs(box[0]-.5) < .18 and box[1] < .44 and box[4] >= .30):
            self.tracking -= 1-self.pursuit_step(box)/8
            self.phase = 'close_in'
            self.aim_camera = np.array([0., self.yaw_correction(box[0]-.5)], dtype=np.float32)
            self.chase_pos = s['x'], s['z']
            return self._advance(s, 'forward', self.strikes)
        return FastAim.choose_pursuit(self, s, box)

    def _goal(self, action, s):
        if action not in MOVES or self.stage not in ('wood','hunt') or self.retired:
            return None
        if self.phase == 'explore':
            return Goal('explore', far=True)
        if self.phase == 'approach':
            return Goal('wood', self.target[0]-.5 if self.target else 0.,
                        far=bool(self.target and self.target[2]<.12))
        if self.phase == 'close_in' and self.target:
            u,_,w,h = self.target[:4]
            return Goal('chase', u-.5, max(w,h)<.12, s['ticks']<self.climb_until, self.lock)
        if self.phase in ('seek_drop','pickup','collect'):
            return Goal('pickup', lock=self.lock)
        if self.phase == 'recover_target':
            return Goal('recover', lock=self.lock)
        return None

    def _cancel_stride(self):
        self.aim_camera = self.recovery_camera = self.side = None
        self.motion_start = self.chase_pos = self.approach_from = None
        self.motion_ticks = 0

    def decide(self, pov, s):
        action = super().decide(pov, s)
        if self.phase == 'check_ground' and self.lock is not None:
            self.ground_checks.append((s['x'],s['z'],s['ticks']))
            if len(self.ground_checks) == 3:
                a,b,t = self.ground_checks[0]
                if s['ticks']-t <= 96 and math.hypot(s['x']-a,s['z']-b)<.5:
                    self.forget()
                    self.phase, self.avoid = 'detour', 3
                    self.feedback.extend(['pitch_loop','released'])
                    self._cancel_stride()
                    return self.turn_away(s,60)
        self.goal = self._goal(action, s)
        if self.goal is None:
            return action
        self.stride = self.motion_policy.plan(self.goal, pov, s)
        self.side = self.stride.side
        if self.stride.action in MOVES:
            return self.stride.action
        self._cancel_stride()
        if self.stride.reason == 'blind':
            self.phase = 'check_ground'
        else:
            if self.stage == 'wood':
                self.clear_target()
                self.relocating = 3
            self.forget()
            self.avoid = self.detour = 3
            self.phase = 'detour'
            if self.stride.reason != 'blocked':
                self.hazard = self.stride.reason
        return self.stride.action

    def choose(self, observation, state):
        # B can take over a complete decision without calling the skill.
        self.goal = self.stride = self.target = self.hazard = None
        self.aim_camera = self.recovery_camera = self.side = None
        self.feedback = []
        previous_lock = self.lock
        action = super().choose(observation, state)
        allowed = self.stride is not None and action in MOVES and self.stride.action == action
        self.motion_policy.executed(state, allowed)
        if allowed:
            if self.stride.reason in ('step','flank'):
                self.feedback.append(self.stride.reason)
        elif self.stride is not None:
            self._cancel_stride()
        if previous_lock is not None and previous_lock != self.lock and 'released' not in self.feedback:
            self.feedback.append('released')
        return action


class IntegratedAgent(NavigationDay, RuleAgent):
    """B's V2 wraps the shared motion proposal. Safety owns the final decision."""
    def reset(self):
        super().reset()
        # Two-tick pursuit needs 40 observations for V2's 80-tick history.
        self.trail = deque(maxlen=48)

    def navigation_stage(self):
        return self.stage in ('wood','hunt') and not self.retired

    def navigation_active(self):
        return self.navigation_stage() or super().navigation_active()

    def _start(self, p, reason):
        if self.stage == 'wood':
            self.clear_target()
            self.relocating = 3
        super()._start(p,reason)

    def _normal(self, pov, s, p, view, speed):
        action = super()._normal(pov,s,p,view,speed)
        # The older safety layer calls a water veto avoid_water. Feed this
        # into B's consistent turn memory as well as the older bank signal.
        if (self.navigation_stage() and self.hazard in ('water','bank_edge')
                and not self.shore_log and water_ahead(pov)):
            return self._water_turn(s, view.turn(), 'shared')
        return action

    def decide(self, pov, s):
        action = super().decide(pov,s)
        if self.phase in ('inspect','landing','ground_level','inspect_turn','bank',
                          'route_scan','route_walk','route_end','swim_out','avoid_lava'):
            self._cancel_stride()
            self.target = None
            self.feedback.append('terrain_'+self.phase)
            if self.phase in ('bank','avoid_lava','inspect_turn'):
                self.hazard = self.hazard or self.probe_log.get('reason') or self.phase
                if self.stage == 'wood':
                    self.clear_target()
                    self.relocating = 3
        return action


class TimedNavigation(IntegratedAgent):
    """N1.1+B keeps the stall budget of three eight-tick movement commands."""
    min_move_ticks = 24

    def reset(self):
        super().reset()
        self.dry_exits = deque(maxlen=4)

    def _release(self, p, success):
        # A two-block escape can lead back to the same pocket over and over.
        # Count only successful dry, blocked-hunt exits, never water recovery.
        dry = (success and self.stage=='hunt' and not p.swimming and
               self.rescue['reason']=='blocked')
        action = super()._release(p,success)
        if not dry:
            self.dry_exits.clear()
            return action
        self.dry_exits.append(p)
        if (len(self.dry_exits)==4 and p.t-self.dry_exits[0].t<=640 and
                all(p.distance(q)<=3.5 and abs(p.y-q.y)<=2 for q in self.dry_exits)):
            self.retired = True
            self.risk_reason = 'route_cycle'
            self.nav_log['event'] = self.risk_reason
        return action


def build(version='N1+B', weights=None, *, device=None, target_control=None):
    if version in ('U1', 'U1-no-mine', 'U1-T4C', 'U1-T4C+D',
                   'U2', 'U2-no-mine', 'U2-T4C', 'U2-T4C+D'):
        from mc_rl.unified import build_unified
        sam = '-T4C' in version
        return build_unified(weights, device=device or ('cuda' if sam else 'auto'),
                             sam=sam, depth=version.endswith('+D'),
                             mining=not version.endswith('-no-mine'), dynamic=version.startswith('U2'),
                             target_control=target_control)
    if target_control is not None:
        raise ValueError('Target control requires a unified U1/U2 agent')
    if version in ('N2-RGB+D', 'T4C+D'):
        if device not in (None, 'cuda'):
            raise ValueError('Depth experiments require CUDA')
        from mc_rl.depth_gate import load_depth
        agent = build(version[:-2], weights, device='cuda')
        agent.depth_gate = load_depth()
        return agent
    folder = Path(weights) if weights else Path(__file__).resolve().parents[1]/'weights'
    from mc_rl.graded_agent import GradedAgent, RGBNavigation
    from mc_rl.adaptive_aim import AdaptiveAim, BrakingAim
    if version in ('T4C','T4C1'):
        from mc_rl.graph_aim import GraphAim
        if device not in (None,'cuda'):
            raise ValueError('T4C requires CUDA')
        return GraphAim(DayVision(folder/'trunk.torchscript',device='cuda'),
                        GuardedPrey(DayVision(folder/'prey.torchscript',device='cuda')),
                        single=version=='T4C1')
    if version in ('T3','T4'):
        from mc_rl.visual_tracking import BotAim, MaskAim
        cls = BotAim if version=='T3' else MaskAim
    else:
        cls = {'T1': AdaptiveAim, 'T2': BrakingAim, 'N2': GradedAgent, 'N2-RGB': RGBNavigation,
           'guard': GuardedDayController, 'H5.1': SidePathAim,
           'N1': RuleAgent, 'N1+B': IntegratedAgent, 'N1.1+B': TimedNavigation}[version]
    return cls(DayVision(folder/'trunk.torchscript', device=device),
               GuardedPrey(DayVision(folder/'prey.torchscript', device=device)))
