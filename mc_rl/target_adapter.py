"""Connect visible target control to U1/U2 without bypassing safety or changing the clock."""
from dataclasses import replace

import numpy as np

from mc_rl.day_navigation import MOVES
from mc_rl.fast_aim import COOLDOWN
from mc_rl.macros import expand
from mc_rl.rule_motion import Stride
from mc_rl.target_control import Command, TargetFrame


class TargetAdapter:
    """Mixin for the unified skill runner. A missing controller preserves the baseline."""

    def _begin_control(self, terrain):
        self._control_terrain = terrain
        self._control_move = self._control_camera = None

    def _control_target(self, s, box, phase, action, cooldown=0, can_attack=False):
        control = self.target_control
        if (control is None or self.active not in control.skills or box is None or
                self.nav_log['level'] in ('emergency', 'block') or self.withdrawing):
            return Command()
        hunt = self.active == 'hunt'
        camera = self.aim_camera if hunt else None
        if camera is None:
            camera = expand(action, s, 8)[0].get('camera', (0., 0.))
        rule = Command(action if action in MOVES else 'stay', tuple(map(float, camera)),
                       action == 'attack')
        frame = TargetFrame(
            self.active, phase, int(s['ticks']), self.lock if hunt else None,
            tuple(map(float, box[:5])), self._control_terrain, self.nav_log['level'],
            s['pitch'], s['life'], s['food'], s['air'], s['stuck'],
            self.prey.speed if hunt else 0., cooldown, rule, can_attack,
            self.pursuit_step(box) if hunt else 8)
        choice = control.select(frame, self.nav_log)
        self._control_camera = choice.camera
        if choice.move not in ('keep', 'stay') and action not in MOVES and choice.camera is None:
            # Turning and walking may share a pulse. Preserve the original turn.
            self._control_camera = rule.camera
        return choice

    def _motion_command(self, action, choice):
        if choice.move == 'keep':
            return action
        if choice.move == 'stay':
            return 'noop' if action in MOVES else action
        side = next((d for d in ('left', 'right') if choice.move.startswith(d)), None)
        action = 'forward_jump' if choice.move.endswith('jump') else 'forward'
        self._control_move = Stride(action, side, 'policy')
        return action

    def choose_pursuit(self, s, box):
        # This hook runs before FeedbackAim registers a hit sample and before
        # FastAim turns a strike into a press/release sequence.
        last, strikes, pickup = self.last_attack, self.strikes, self.pickup
        action = super().choose_pursuit(s, box)
        if self.target_control is None or self.phase not in ('track', 'close_in', 'strike', 'cooldown'):
            return action
        u, v, w, h = box[:4]
        close = max(w, h) >= .20 or (s['pitch'] >= 14 and max(w, h) >= .125)
        aligned = abs(u-.5) <= w*.5+.025 and abs(v-.5) <= h*.5+.025
        cooldown = max(0, COOLDOWN - (s['ticks'] - last))
        can_attack = close and aligned and strikes < 2 and not cooldown
        choice = self._control_target(s, box, self.phase, action, cooldown, can_attack)
        if action == 'attack' and choice.attack is False:
            self.last_attack, self.strikes, self.pickup = last, strikes, pickup
            self.phase = 'track'
            return 'noop'
        if action == 'attack':
            return action
        if choice.attack:
            self.last_attack, self.strikes, self.pickup = s['ticks'], strikes+1, 3
            self.phase = 'strike'
            self.chase_pos = self.motion_start = None
            self.motion_ticks = 0
            return 'attack'
        result = self._motion_command(action, choice)
        if result in MOVES and action not in MOVES:
            self.phase = 'close_in'
            return self._advance(s, result, self.strikes)
        if result not in MOVES and action in MOVES:
            self.chase_pos = self.motion_start = None
            self.motion_ticks = 0
            self.phase = 'track'
        return result

    def _static_target(self, proposal, s):
        # Deliberate cuts, placement, craft and pickup stay with the skill.
        if (self.target_control is None or self.active not in ('wood', 'mine') or
                proposal.phase not in ('aim', 'approach') or proposal.target is None):
            return proposal
        choice = self._control_target(s, proposal.target, proposal.phase, proposal.action)
        action = self._motion_command(proposal.action, choice)
        if self.active == 'wood' and proposal.action in MOVES and action not in MOVES:
            self.skills['wood'].controller.approach_from = None
        return replace(proposal, action=action)

    def _arbitrate(self, s, p, action, terrain, level, reason):
        result = super()._arbitrate(s, p, action, terrain, level, reason)
        # Only replace a permitted forward stride. Keep depth veto, terrain
        # diversion, stall recovery and caution speed limits authoritative.
        if self._control_move is not None and level == 'clear' and result in MOVES:
            self.stride = self._control_move
            self.side = self.stride.side
            return self.stride.action
        return result

    def _end_control(self, action):
        if self.target_control is None:
            return
        trace = self.nav_log.get('control')
        if trace is None:
            if self.target_control.key is not None:
                self.target_control.reset()
            return
        trace['macro'] = action
        if (action != self.proposal.action or self.phase != self.proposal.phase or
                self.nav_log.get('event') in ('yield', 'divert')):
            self._control_camera = None
            trace['override'] = self.phase
        if self._control_move and self.stride != self._control_move:
            trace['override'] = self.phase

    def _emit(self, steps, repeat):
        commands = super()._emit(steps, repeat)
        trace = self.nav_log.get('control')
        if trace is not None:
            if self._control_camera is not None:
                for cmd in commands:
                    cmd['camera'] = np.asarray(self._control_camera, dtype=np.float32)
            trace['duration'] = len(commands)
            trace['sent'] = []
        return commands

    def _action(self, override, observation, env):
        command = super()._action(override, observation, env)
        trace = self.nav_log.get('control')
        if trace is not None:
            # Count real ticks only. A later safety interruption may discard the queue.
            trace['sent'].append(dict(
                keys=[k for k in ('forward','jump','left','right','attack') if command.get(k)],
                camera=list(map(float, command['camera']))))
        return command
