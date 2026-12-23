"""Opt-in hunting navigation for V1. Only public RGB, pose and action history."""
from collections import deque
from dataclasses import dataclass
import math

from mc_rl.day_lookdown import LookDownDay
from mc_rl.day_safety import GroundView
from mc_rl.forager import water_ahead
from mc_rl.woodland_v2 import exposed_drop
from mc_rl.woodland_v4 import angle, bearing


MOVES = ('forward', 'forward_jump')
TURNS = ('turn_left_big', 'turn_right_big')
AVOID = ('bank', 'ledge', 'detour', 'steer', 'inspect_turn', 'avoid_lava')


def fraction(view, top, bottom, left=.42, right=.58):
    # At steep pitch the visible part of a projected landing strip may be
    # narrower than one sampled row. It supplies no positive water evidence.
    region = view.region(view.water, top, bottom, left, right)
    return float(region.mean()) if region.size else 0.


def landing_water(view, pitch, distance):
    """Project a flat-ground estimate using the camera scale used by Hunter.

    At the horizon the landing can be below the image. The lower strip is
    only a prompt to tilt the camera, never evidence of measured depth.
    """
    slope = math.atan2(1.62, distance) - math.radians(pitch)
    center = .5 + math.tan(max(-1.1, min(1.1, slope))) / 1.4
    center = min(.875, max(.125, center))
    # At a steep tilt the top of the projection can include blue sky
    # or a distant coastline, especially on a slope. Count ground only.
    if center+.125 <= .40:
        return 0.
    return fraction(view, max(.40, center-.125), center+.125)


@dataclass
class Step:
    t: float
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    phase: str = ''
    action: str = ''
    score: float = None
    swimming: bool = False
    side_lanes: tuple = ()

    @classmethod
    def here(cls, s):
        return cls(*(float(s[k]) for k in ('ticks', 'x', 'y', 'z', 'yaw', 'pitch')))

    def distance(self, other):
        return math.hypot(other.x-self.x, other.z-self.z)


def stuck_reason(history, here, min_move_ticks=0):
    """Check executed actions only. Normal surveys and aiming do not count."""
    recent = [p for p in history if 0 < here.t-p.t <= 80]
    turns = []
    for p in recent:
        if p.phase in AVOID and p.action in TURNS:
            turns.append(p)
        elif p.action != 'look_level':
            turns.clear()
    if len(turns) >= 4:
        a, b, c, d = turns[-4:]
        if max(a.distance(p) for p in (b, c, d, here)) < 1:
            if a.action == b.action == c.action == d.action:
                return 'spin'
            if (a.action == c.action and b.action == d.action and
                    abs(angle(a.yaw-c.yaw)) < 5 and abs(angle(a.yaw-here.yaw)) < 5):
                return 'reversal'
    if (recent and here.t-recent[0].t >= 80 and
            sum(p.action in MOVES for p in recent) >= 3 and
            max(recent[0].distance(p) for p in recent+[here]) < 2):
        # A high-frequency pursuit decision may cover only two of the
        # original eight ticks. Count only actual time spent advancing.
        if min_move_ticks:
            moving = sum(q.t-p.t for p,q in zip(recent,recent[1:]+[here])
                         if p.action in MOVES)
            if moving < min_move_ticks:
                return None
        return 'blocked'
    return None


class WaterState:
    """Require supporting motion or relative height evidence for shallow water."""
    def __init__(self):
        self.mode = 'land'
        self.wet = self.dry = 0
        self.ground = deque(maxlen=12)
        self.water_floor = None
        self.settling = False

    def update(self, p, view, wide, air, previous):
        bottom = fraction(view, .84, 1, .36, .64)
        near = bottom > .55 and p.pitch >= -10
        warning = wide or view.water_path() or near
        self.wet = self.wet+1 if near else 0
        self.dry = self.dry+1 if (not warning and abs(p.pitch) <= 45) else 0
        self.settling = False
        if self.mode == 'water':
            # Looking into a bank can fill the image with grass before the
            # avatar has climbed out. Verify support above the wet floor.
            self.water_floor = min(p.y, self.water_floor)
            raised = p.y >= self.water_floor+.75 and abs(p.y-round(p.y)) < .015
            stable = previous is not None and abs(previous.y-p.y) < .015
            self.settling = raised and air == 300 and self.dry < 2 and not stable
            if not raised or air < 300 or (self.dry < 2 and not stable):
                return self.mode
            self.ground.clear()
            self.water_floor = None
            self.wet = 0

        # Do not infer immersion from high-altitude blue scenery or from
        # losing a block of jump height. Keep the last stable dry support.
        recent = [g for g in self.ground if p.t-g.t <= 48 and p.distance(g) < 4]
        fell = recent and recent[-1].y-p.y >= .7
        slowed = (previous and previous.action in MOVES and
                   p.distance(previous) < .5 and self.wet >= 3)
        if ((air < 300 and warning) or
                (self.wet >= 2 and (p.y < 62.95 or fell or slowed))):
            self.mode = 'water'
            self.water_floor = math.floor(p.y)
        else:
            self.mode = 'bank' if warning else 'land'
            if (self.mode == 'land' and abs(p.pitch) <= 45 and
                    abs(p.y-round(p.y)) < .05 and
                    (not previous or previous.action != 'forward_jump')):
                if self.ground and self.ground[-1].distance(p) < .45:
                    self.ground.pop()
                self.ground.append(p)
        return self.mode


def route_score(view, pov, p, swimming):
    """Reject hot or exposed directions. Prefer a dry central lane along shore."""
    if abs(p.pitch) > 3 or view.lava() or exposed_drop(pov):
        return None
    lane = fraction(view, .65, .98)
    far = fraction(view, .53, .72)
    sides = fraction(view, .55, .95, .12, .88)
    if not swimming:
        # Steer toward an off-centre opening only after the straight routes
        # fail. Recheck from the new camera direction before stepping.
        choices = []
        for delta in (-15, 15):
            center = .5 + math.tan(math.radians(delta))/1.4
            wet = fraction(view,.61,.95,center-.075,center+.075)
            if wet < .09:
                choices.append((p.yaw+delta,1-wet))
        p.side_lanes = tuple(choices)
        if lane > .09 or far > .22:
            return None
    # From water the near field may be all blue. Look for a bank just beyond
    # it, with more weight on the middle of the view than the sides.
    return 1 - (.55*far + .30*lane + .15*sides)


class NavigationDay(LookDownDay):
    """V1 plus landing checks, shallow-water escape and bounded local replanning."""
    min_move_ticks = 0

    def reset(self):
        super().reset()
        self.water_state = WaterState()
        self.trail = deque(maxlen=16)
        self.failed = deque(maxlen=10)
        self.jump_stride = 1.5
        self.probe_jump = None
        self.inspection = self.checked_pose = None
        self.rescue = None
        self.retry_at = 0
        self.last_failure = None
        self.nav_log = {}

    def navigation_active(self):
        return self.hunting

    def decide(self, pov, s):
        self.nav_log = {}
        self.probe_log = {}
        if not self.navigation_active() or self._interrupt(s):
            self.inspection = self.checked_pose = self.rescue = None
            self.trail.clear()
            if s['air'] < 292:
                self.water_state.mode = 'water'
                self.water_state.water_floor = math.floor(s['y'])
            return super().decide(pov, s)

        p = Step.here(s)
        last = self.trail[-1] if self.trail else None
        view = GroundView(pov)
        wide = bool(water_ahead(pov))
        mode = self.water_state.update(p, view, wide, s['air'], last)
        p.swimming = mode == 'water'
        p.score = route_score(view, pov, p, p.swimming)
        self.nav_log = dict(mode=mode)
        speed = self.motion(p, last)
        if self.rescue is None and p.t >= self.retry_at:
            reason = 'swim' if mode == 'water' else stuck_reason(self.trail, p, self.min_move_ticks)
            if reason:
                self._start(p, reason)
        if self.rescue is not None:
            # _interrupt already delegates a dark descent to the parent.
            self.dark_steps = 0
            action = self._escape_route(p, view, wide)
        elif self.inspection is not None:
            action = self._confirm(s, p, view)
        else:
            action = self._normal(pov, s, p, view, speed)

        p.phase, p.action = self.phase, action
        if self.navigation_stage():
            self.trail.append(p)
        return action

    def motion(self, p, last):
        speed = 0.
        if last and last.action in MOVES:
            speed = p.distance(last)*8/max(1, p.t-last.t)
            if last.action == 'forward_jump' and .5 <= speed <= 2.5 and not p.swimming:
                self.jump_stride = .75*self.jump_stride + .25*speed
        return speed

    def _range(self, speed):
        # Eight ticks per movement command, plus residual forward momentum.
        return max(1.65, min(2.55, self.jump_stride+.30+.32*speed))

    def _normal(self, pov, s, p, view, speed):
        action = super().decide(pov, s)
        # Share V1's three views when it is already looking at a possible drop.
        event = self.probe_log.get('event')
        if event == 'start':
            self.probe_jump = (self._range(speed)
                               if self.probe_log['proposed'] == 'forward_jump' else None)
        elif event == 'sample' and self.probe_jump:
            # Once stationary, remove the approach momentum from the range.
            distance = min(1.8,self.probe_jump) if p.pitch >= 30 else self.probe_jump
            wet = landing_water(view, p.pitch, distance)
            self.nav_log.update(landing=round(wet,4),event='shared')
            if wet > .10:
                self.samples[-1].update(water=True, turn=view.turn())
                if self.verdict in ('clear','drop'):
                    self.verdict = self.probe_log['verdict'] = 'water'
        elif event == 'resume' and self.probe_jump:
            self.checked_pose = Step.here(s)
        if not self.navigation_stage() or action not in MOVES or self._interrupt(s):
            return action
        return self.check_landing(s, p, view, speed, action)

    def check_landing(self, s, p, view, speed, action):
        """Apply the additional safety check to an existing hunt movement proposal."""
        if view.lava():
            return self._avoid_heat(s, view)
        if p.pitch < -12 or (action == 'forward_jump' and p.pitch > 60):
            self.phase = 'ground_level'
            self.chase_pos = None
            return 'look_level'
        dist = self._range(speed)
        if action == 'forward':
            if p.pitch < 15:
                return action
            dist = 1.75
        wet = landing_water(view, p.pitch, dist)
        self.nav_log.update(landing=round(wet, 4), distance=round(dist, 2))
        if action == 'forward_jump':
            # Horizon water far beyond the proposed jump should not require
            # another scan after every stride on a dry approach.
            suspect = (wet > .09 or fraction(view,.77,1,.36,.64) > .12 or
                       (p.pitch >= 12 and view.water_path()))
        else:
            # A central small pool can be diluted by the two wider masks.
            # Require water on both sides of the centre line for a walk.
            suspect = (wet > .18 and p.pitch <= 35 and
                       min(fraction(view,.5,.72,a,b) for a,b in ((.43,.5),(.5,.57))) > .12)
        if not suspect:
            return action
        if (self.checked_pose and 0 <= p.t-self.checked_pose.t <= 24 and
                p.distance(self.checked_pose) < .35 and abs(angle(p.yaw-self.checked_pose.yaw)) < 4
                and abs(p.pitch-self.checked_pose.pitch) < 3):
            self.checked_pose = None
            return self._veto(s, view) if wet >= .25 else action
        self.nav_log.update(event='inspect', proposed=action)
        self.chase_pos = None
        if p.pitch >= 45:
            return self._veto(s, view)
        self.inspection = (p, dist, max(30, p.pitch+15))
        self.phase = 'landing'
        return 'look_down'

    def _avoid_heat(self, s, view):
        self.forget()
        self.phase = 'avoid_lava'
        self.avoid = self.detour = 3
        self.nav_log['event'] = 'lava'
        return view.turn()

    def _veto(self, s, view):
        self.nav_log['event'] = 'veto'
        return self._water_turn(s, view.turn(), 'landing')

    def _confirm(self, s, p, view):
        start, distance, goal = self.inspection
        self.phase = 'landing'
        if view.lava():
            self.inspection = None
            return self._avoid_heat(s, view)
        if (p.t-start.t > 32 or abs(angle(p.yaw-start.yaw)) > 5 or
                abs(start.y-p.y) > 1.6 or p.distance(start) > 1.4):
            self.inspection = None
            self.nav_log['event'] = 'unstable'
            return 'look_level'
        if p.pitch < goal-3:
            return 'look_down'
        self.inspection = None
        wet = landing_water(view, p.pitch, distance)
        self.nav_log.update(landing=round(wet, 4), distance=round(distance, 2))
        if wet > .10 or fraction(view,.75,1) > .13:
            return self._veto(s, view)
        self.nav_log['event'] = 'clear'
        # Restore the pitch and let the hunter choose again on a fresh image.
        self.checked_pose = Step(p.t, p.x, p.y, p.z, p.yaw, start.pitch)
        return 'look_up' if start.pitch > 0 else 'look_level'

    def _start(self, p, reason):
        if not self.navigation_stage():
            self.stage = 'hunt'
        self.origin = self.inspection = self.checked_pose = self.shore = None
        self.second_turn = self.last_xz = None
        self.no_progress = self.scan_left = self.slow_steps = 0
        self.forget()
        self.rescue = dict(start=p, reason=reason, heading=None, views=[], attempts=0,
                           steps=0, start_move=None, swimming=self.water_state.mode == 'water')
        # Avoid another full rotation if we just saw part of the panorama.
        for prior in self.trail:
            if (p.t-prior.t <= 56 and p.distance(prior) < .55 and
                    abs(prior.pitch) < 3 and prior.swimming == p.swimming):
                self._remember(prior)
            if reason == 'blocked' and prior.action in MOVES and p.distance(prior) < 1:
                self.failed.append(prior)

    def _remember(self, p):
        views = self.rescue['views']
        views[:] = [q for q in views if p.distance(q) < .55 and abs(angle(q.yaw-p.yaw)) > 20]
        views.append(p)

    def _best(self, p):
        # Prefer untried lanes. A recently traversed dry point is a fallback
        # bearing only: it has to pass the same live terrain check.
        back = next((bearing(q.x-p.x, q.z-p.z) for q in reversed(self.water_state.ground)
                     if .9 < q.distance(p) < 6 and p.t-q.t < 160), None)
        options = []
        for q in self.rescue['views']:
            for yaw, quality in ((q.yaw,q.score), *q.side_lanes):
                if quality is None:
                    continue
                failed = any(f.distance(p) < 2 and p.t-f.t < 192 and
                             abs(angle(yaw-f.yaw)) < 12 for f in self.failed)
                retreat = back is not None and abs(angle(yaw-back)) < 33
                if failed and not retreat:
                    continue
                score = quality - abs(angle(yaw-p.yaw))*.0003
                options.append((not failed, yaw==q.yaw, score + .08*retreat, yaw))
        return max(options)[-1] if options else None

    def _release(self, p, success):
        self.rescue = self.shore = None
        self.trail.clear()
        self.no_progress = self.slow_steps = 0
        self.avoid = self.detour = 2
        self.last_xz = self.second_turn = None
        if success:
            self.water_turns = 0
            self.last_failure = None
        elif not p.swimming:
            # Two exhausted searches in one spot should not restart the
            # same hunt loop forever. Preserve the parent's shelter fallback.
            last = self.last_failure
            if last and p.t-last.t < 320 and p.distance(last) < 1:
                self.retired = True
                self.risk_reason = 'no_dry_route'
            self.last_failure = p
        self.retry_at = p.t + (24 if success else 48)
        self.nav_log['event'] = 'exit' if success else 'no_route'
        self.phase = 'route_end'
        return 'look_level' if abs(p.pitch) > 3 else 'noop'

    def _retry(self, p):
        self.failed.append(p)
        r = self.rescue
        if r['steps']:
            r['views'].clear()
        r.update(heading=None, steps=0, start_move=None, attempts=r['attempts']+1)
        if r['attempts'] >= 2:
            return self._release(p, False)
        self.phase = 'route_scan'
        self.nav_log['event'] = 'retry'
        return 'look_level' if abs(p.pitch) > 3 else 'turn_right_big'

    def _escape_route(self, p, view, wide):
        return self._escape_observed(p, view.lava(), wide or view.water_path(),
                                     max(fraction(view,.52,.98), landing_water(view,p.pitch,1.75)))

    def _escape_observed(self, p, hot, wet, landing):
        r = self.rescue
        self.phase = 'route_scan'
        self.nav_log.update(reason=r['reason'], event='scan', attempt=r['attempts'])
        if p.t - r['start'].t >= 176:
            return self._release(p, False)
        if p.swimming and self.water_state.settling:
            self.nav_log['event'] = 'settle'
            return 'noop'
        if r['swimming'] and not p.swimming:
            return self._release(p, True)
        if p.swimming and not r['swimming']:
            r.update(swimming=True, views=[], heading=None, steps=0, reason='swim')
        if r['steps'] and not p.swimming and p.distance(r['start']) >= 2:
            return self._release(p, True)
        if r['heading'] is None:
            if abs(p.pitch) > 3:
                return 'look_level'
            self._remember(p)
            if len(r['views']) < 6:
                # Extend the panorama on the unobserved side.
                right_seen = any(abs(angle(q.yaw-p.yaw-60)) < 20 for q in r['views'])
                return 'turn_left_big' if right_seen else 'turn_right_big'
            r['heading'] = self._best(p)
            if r['heading'] is None:
                return self._release(p, False)

        delta = angle(r['heading']-p.yaw)
        self.nav_log.update(heading=round(r['heading'], 2), event='align')
        if abs(delta) > 8:
            if abs(p.pitch) > 3:
                return 'look_level'
            if abs(delta) < 38:
                return 'turn_right' if delta > 0 else 'turn_left'
            return 'turn_right_big' if delta > 0 else 'turn_left_big'

        if hot or (abs(p.pitch) <= 3 and p.score is None):
            return self._retry(p)
        if r['steps'] >= 3 and p.distance(r['start_move']) < .6:
            return self._retry(p)
        if r['steps'] >= 6:
            r.update(heading=None, views=[], steps=0)
            return 'look_level'
        if not p.swimming:
            # Inspect the narrow route between side water before committing.
            # Walking keeps the escape controllable. Never jump a dry gap here.
            if p.pitch < 27 and (wet or p.pitch > 3):
                self.nav_log['event'] = 'check_lane'
                return 'look_down'
            if p.pitch >= 27 and landing > .08:
                return self._retry(p)
        elif abs(p.pitch) > 3:
            return 'look_level'
        if not r['steps']:
            r['start_move'] = p
        r['steps'] += 1
        self.phase = 'swim_out' if p.swimming else 'route_walk'
        self.nav_log['event'] = self.phase
        return 'forward_jump' if p.swimming else 'forward'
