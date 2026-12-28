"""Optional motion-aware arbiter for the single-frame terrain sensor."""
from dataclasses import replace
from math import cos, radians, sin
from time import perf_counter

from mc_rl.terrain_direction import ACTIONS, LANDING


def _close(p, q, ticks, distance):
    return (q is not None and 0 < p.t-q.t <= ticks and p.distance(q) <= distance
            and abs(p.y-q.y) < .35 and abs((p.yaw-q.yaw+180) % 360-180) <= 5)


class DirectionGate:
    """Per-agent state. Recheck a real downward observation before restoring pitch."""

    def __init__(self, sensor):
        self.sensor = sensor
        self.reset()

    def reset(self):
        self.last = self.pending = self.checked = self.launch = self.warning = None
        self.last_action = self.last_side = self.last_verdict = None

    def review_stride(self, agent, frame, s, p, terrain, level, reason):
        """Called before skill feedback so a cancelled stride never counts as executed."""
        action = agent.proposal.action
        if level in ('emergency', 'block'):
            self.pending = self.checked = None
            if action in ACTIONS:
                agent.nav_log['depth'] = dict(status='veto', trigger=reason)
                return agent._arbitrate(s, p, action, terrain, level, reason)
            return None
        if action in ACTIONS:
            # The motion policy can downgrade a jump, or add a flank. Check
            # the actual command, and preserve any prior cancellation.
            action = agent._arbitrate(s, p, action, terrain, level, reason)
            if action not in ACTIONS:
                self.pending = self.checked = None
                return action
            side = agent.side
        elif action == 'look_level' and self.pending:
            _, action, side = self.pending
        else:
            return None
        check = self.check(frame, p, action, level, reason, side=side)
        agent.nav_log['depth'] = check
        if check['verdict'] == 'pass':
            if agent.proposal.action == 'look_level':
                self.checked = replace(p), action, side
                self.launch = None
                return 'look_level'
            return action
        agent._cancel_stride()
        if check['verdict'] == 'inspect':
            agent.phase = 'check_ground'
            return 'look_down'
        # Unsupported landings also require a new heading. Never allow the
        # ordinary "unknown" fall-through used by the legacy scalar gate.
        return agent._yield_or_turn(s, p, terrain, 'ledge')

    def check(self, frame, p, action, level, reason, *, side=None):
        if level in ('block', 'emergency'):
            self.pending = self.checked = None
            return dict(status='veto', trigger=reason, verdict='block')
        if action not in ACTIONS:
            raise ValueError('Expected a forward stride')
        started = perf_counter()
        old = self.last
        if old is not None and p.t < old.t:
            self.reset()
            old = None
        checked, pending = self.checked, self.pending
        self.checked = self.pending = None
        if (checked and checked[1:] == (action, side) and _close(p, checked[0], 10, .25)
                and abs(p.pitch) <= 10 and level == 'clear'):
            if action != 'forward':
                self.launch = replace(p)
            return dict(status='reuse', trigger='checked_landing', verdict='pass',
                        source_tick=checked[0].t)
        follow = bool(pending and pending[1:] == (action, side) and
                      _close(p, pending[0], 12, .45))
        if follow and p.pitch < pending[0].pitch+6:
            return dict(status='invalid', trigger='no_new_view', verdict='unknown')
        jump = action != 'forward'
        moving = old is not None and 0 < p.t-old.t <= 12 and self.last_verdict == 'pass'
        if (not follow and not jump and not side and level == 'clear' and moving
                and self.last_action == action and not self.last_side and _close(p, old, 12, .45)
                and abs(old.pitch-p.pitch) <= 3):
            return dict(status='reuse', trigger='near', verdict='pass', source_tick=old.t)

        pan = {'left': -45., 'right': 45., None: 0.}[side]
        landing = LANDING[action]
        if moving and not follow:
            # Project residual motion into the current camera basis. A single
            # observation never assumes knowledge of actual player velocity.
            yaw = radians(p.yaw)
            dx, dz = p.x-old.x, p.z-old.z
            gain = min(1., 3./(p.t-old.t))
            landing += max(-.35, min(.45, gain*(dz*cos(yaw)-dx*sin(yaw))))
            if side is None:
                # At yaw zero Minecraft faces +Z, and camera right is -X.
                pan = max(-12., min(12., -gain*25*(dx*cos(yaw)+dz*sin(yaw))))
        lift = 0.
        if self.launch and 0 < p.t-self.launch.t <= 20:
            rise = p.y-self.launch.y
            if .2 < rise <= 1.3:
                lift = rise
            else:
                self.launch = None
        else:
            self.launch = None

        observation = self.sensor.measure(frame, yaw=p.yaw, pitch=p.pitch, tick=p.t,
                                          stride=landing, action=action, pan=pan,
                                          lift=lift, recheck=follow)
        e = observation['stride']
        state = e['state']
        # A transient view of a wall at the apex must not erase the last
        # unsupported takeoff. Discard history after a turn or displacement.
        if (self.warning and 0 < p.t-self.warning.t <= 16 and not follow
                and p.distance(self.warning) < 3.5
                and abs((p.yaw-self.warning.yaw+180) % 360-180) <= 12
                and abs(p.y-self.warning.y) > .2 and state == 'pass'):
            state = e['state'] = 'unknown'
            e['score'] = e['confidence'] = None
            e['reasons'].append('airborne_after_warning')
        if state == 'pass':
            self.warning = None
            if jump and self.launch is None:
                self.launch = replace(p)
        elif state == 'danger' or any(k in e['reasons'] for k in
                                      ('unconfirmed_drop', 'occluded_landing', 'missing_ground')):
            self.warning = replace(p)
        verdict = {'danger': 'block', 'pass': 'pass'}.get(state)
        if verdict is None:
            if (not follow and p.pitch <= 10 and not lift
                    and 'airborne_after_warning' not in e['reasons']):
                verdict = 'inspect'
                self.pending = replace(p), action, side
            else:
                verdict = 'unknown'
        self.last = replace(p)
        self.last_action, self.last_side, self.last_verdict = action, side, verdict
        return dict(status='call', verdict=verdict, action=action, side=side, lift=lift,
                    trigger='recheck' if follow else reason or ('jump' if jump else 'walk'),
                    height=e['drop_blocks'], observation=observation,
                    ms=round(1000*(perf_counter()-started), 2))
