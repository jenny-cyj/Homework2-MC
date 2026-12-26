"""P0 skill adapters. Decisions are proposals until the common safety check."""
from dataclasses import dataclass
from enum import Enum
import math

from mc_rl.adaptive_aim import yaw_limit
from mc_rl.fast_aim import correction
from mc_rl.focus import FocusedAim
from mc_rl.forager import Forager
from mc_rl.hunter import choose_prey
from mc_rl.local_chase import PursuitDay
from mc_rl.mining import aim
from mc_rl.prey_track import direction
from mc_rl.woodland_v4 import angle, steer
from mc_rl.woodland_v6 import WoodlandV6


class Status(str, Enum):
    RUNNING = 'running'
    SUCCESS = 'success'
    FAILED = 'failed'
    BLOCKED = 'blocked'
    INTERRUPTED = 'interrupted'


@dataclass(frozen=True)
class Proposal:
    action: str
    phase: str
    target: tuple = None
    status: Status = Status.RUNNING


class Aim:
    """Box centres use fractions of the image. Preserve the fast pursuit slew."""
    @staticmethod
    def tracking(offset):
        return correction(offset, yaw_limit(offset))

    @staticmethod
    def horizontal(s, bearing):
        return steer(angle(bearing - s['yaw']))

    @staticmethod
    def box(s, target):
        u, v = target[:2]
        turn = Aim.horizontal(s, s['yaw'] + math.degrees(math.atan(1.4*(u-.5))))
        if turn:
            return turn
        pitch = s['pitch'] + math.degrees(math.atan(1.4*(v-.5)))
        return aim(s, min(45, max(-15, pitch)))


class Pickup:
    """Budget actual pickup strides. Verify each drop against inventory."""
    def __init__(self, item, s):
        self.item, self.before = item, s[item]
        self.elapsed = 0
        self.settling = False

    def gained(self, s):
        return s[self.item] > self.before

    def propose(self, action):
        if self.elapsed >= 24:
            if not self.settling:
                # The last stride may end mid-jump. Allow one stationary
                # inventory sample after landing before declaring a miss.
                self.settling = True
                return Proposal('noop', 'verify_pickup')
            return Proposal('noop', 'pickup_timeout', status=Status.FAILED)
        return Proposal(action, 'pickup')


class Skill:
    item = None

    def reset(self):
        self.status = None
        self.pick = None

    def start(self, s):
        self.reset()
        self.start_tick = s['ticks']
        self.status = Status.RUNNING
        if self.item:
            self.pick = Pickup(self.item, s)

    def step(self, pov, s):
        raise NotImplementedError

    def stop(self, status):
        self.status = status

    def executed(self, proposal, action):
        if self.pick and proposal.phase == 'pickup' and action in ('forward','forward_jump'):
            self.pick.elapsed += 8


class LegacySkill(Skill):
    def __init__(self, controller):
        self.controller = controller

    def reset(self):
        super().reset()
        self.controller.reset()

    def step(self, pov, s):
        c = self.controller
        action = c.choose({'pov': pov}, s)
        return Proposal(action, c.phase, c.target)

    def executed(self, proposal, action):
        super().executed(proposal, action)
        self.controller.previous = action


class Wood(LegacySkill):
    item = 'log'

    def __init__(self, trunk):
        super().__init__(WoodlandV6(trunk, 'wood'))
        self.controller.external_navigation = True

    def step(self, pov, s):
        if self.pick.gained(s):
            self.pick = Pickup(self.item, s)
        p = super().step(pov, s)
        if p.phase == 'pickup':
            return self.pick.propose(p.action)
        if p.phase == 'aim' and self.controller.heading is not None:
            return Proposal(Aim.horizontal(s, self.controller.heading) or p.action, p.phase, p.target)
        return p

    def executed(self, proposal, action):
        super().executed(proposal, action)
        if action != proposal.action and action.startswith('turn'):
            self.controller.clear_target()
            self.controller.relocating = 3


class Craft(LegacySkill):
    def __init__(self, trunk):
        super().__init__(WoodlandV6(trunk, 'tools'))

    def start(self, s):
        super().start(s)
        self.controller.best_logs = 3

    def step(self, pov, s):
        p = super().step(pov, s)
        if p.phase == 'idle':
            return Proposal('noop', 'no_recipe', status=Status.FAILED)
        return p


class Eat(LegacySkill):
    def __init__(self, trunk, prey):
        super().__init__(Forager(trunk, prey))

    def start(self, s):
        super().start(s)
        self.before = s['food']


class Shelter(LegacySkill):
    def __init__(self, trunk, prey):
        super().__init__(PursuitDay(trunk, prey))

    def step(self, pov, s):
        c = self.controller
        action = c.seek_shelter(pov, s)
        return Proposal(action, c.phase)


class Hunt(Skill):
    """Reuse the existing feedback and tracker with their repeat-one emitter."""
    item = 'meat'

    def __init__(self, pilot):
        self.pilot = pilot

    def start(self, s):
        super().start(s)
        h = self.pilot
        h.forget()
        h.prey.clear()
        h.last_meat = s['meat']
        h.hunting = True
        h.scan_left = h.avoid = h.detour = 0
        h.last_xz = h.second_turn = None
        h.dark_steps = h.no_progress = h.slow_steps = h.roam = 0
        h.best_distance = s['dist']
        h.hunt_height = s['y']
        h.sightings.clear()
        self.last_seen = s['ticks']
        self.deadline = s['ticks'] + 600
        self.last_hazard = -100
        self.window_lock = self.window_size = None

    def expired(self, s):
        t, h = s['ticks'], self.pilot
        if t < self.deadline:
            return False
        if (t-self.start_tick >= 1200 or t-self.last_hazard <= 16 or s['damage_recent'] >= 1
                or s['life'] <= 10 or s['food'] <= 10 or t >= h.RETURN_AT):
            return True
        # As in H5, a persistent static box alone earns only the first extension.
        fresh = h.lock is not None and h.seen and t-self.last_seen <= 2
        progress = (self.deadline == self.start_tick + 600 or
                    (h.engagement_strike is not None and t-h.engagement_strike <= 100) or
                    (fresh and self.window_size and max(h.seen[1][2:4]) >= 1.2*self.window_size))
        if not (h.phase == 'pickup' or (h.impact and t-h.impact[0] <= 32)
                or (fresh and progress)):
            return True
        self.deadline += 100
        self.window_lock = self.window_size = None
        return False

    def stop(self, status):
        super().stop(status)
        self.pilot.forget()
        self.pilot.prey.clear()
        self.pilot.hunting = False

    def step(self, pov, s):
        h = self.pilot
        # Eating is scheduled separately, including its retry cooldown.
        h.cooldown = s['ticks']+1
        action = FocusedAim.decide(h, pov, s)
        if h.retired:
            return Proposal('noop', h.risk_reason or 'retired', status=Status.INTERRUPTED)
        if h.target is not None:
            self.last_seen = s['ticks']
            if self.window_lock != h.lock:
                self.window_lock, self.window_size = h.lock, max(h.target[2:4])
        if h.phase in ('seek_drop','pickup','collect') and action in ('forward','forward_jump'):
            return self.pick.propose(action)
        if s['ticks'] - self.last_seen >= 96:
            return Proposal('noop', 'lost_prey', status=Status.FAILED)
        return Proposal(action, h.phase, h.target)

    def executed(self, proposal, action):
        if self.pilot.hazard:
            self.last_hazard = self.pilot.mem.ticks
        if proposal.phase == 'pickup' and action in ('forward','forward_jump'):
            self.pick.elapsed += 2 if self.pilot.recovery_camera is not None else 8


def visible_coal(pov, detector):
    h, w = pov.shape[:2]
    boxes = []
    for kind, (x1,y1,x2,y2), score in detector(pov):
        if kind == 'coal_ore' and score >= .45 and 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h:
            boxes.append(((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h, score))
    return max(boxes, key=lambda b: b[4] - .5*math.dist(b[:2], (.5,.5)), default=None)


class Explore(Skill):
    """Look only while uncommitted. A single frame never starts a pursuit."""
    def __init__(self, prey, minerals):
        self.prey, self.minerals = prey, minerals

    def reset(self):
        super().reset()
        self.last = {}
        self.sighting = None
        self.missed_once = False
        self.scans = self.walk = self.rechecks = 0

    def _confirm_prey(self, boxes, s):
        """Match all current boxes to one preceding target, allowing one blank frame."""
        tick = s['ticks']
        primary = choose_prey(boxes,s['yaw'],None,small=True)
        old = self.sighting
        self.sighting = None
        if old is not None and 0 < tick-old[0] <= 24:
            _,yaw,pitch,size,pos = old
            if math.dist(pos,(s['x'],s['y'],s['z'])) <= .35:
                matches = []
                for b in boxes:
                    candidate = choose_prey([b],s['yaw'],None,small=True)
                    if not candidate:
                        continue
                    y,p = direction(b,s)
                    gap = math.hypot(angle(y-yaw),p-pitch)
                    ratio = math.sqrt(b[2]*b[3])/size
                    if gap <= min(8,2+35*size) and .55 <= ratio <= 1.8:
                        matches.append((gap+2*abs(math.log(ratio)),candidate))
                matches.sort(key=lambda item:item[0])
                if matches and (len(matches)==1 or matches[1][0]-matches[0][0]>.6):
                    return matches[0][1],True
                if not primary and not self.missed_once:
                    self.sighting = old
                    self.missed_once = True
                    return None,False
        self.missed_once = False
        if primary:
            self.sighting = (tick,*direction(primary,s),math.sqrt(primary[2]*primary[3]),
                             (s['x'],s['y'],s['z']))
        return primary,False

    def survey(self, pov, s, hunt, mine):
        seen = {}
        temporal = getattr(self.prey,'small_prey',False) is True
        matched = False
        if hunt:
            boxes = self.prey.candidates(pov, .30)
            if temporal:
                seen['hunt'],matched = self._confirm_prey(boxes,s)
            else:
                seen['hunt'] = choose_prey(boxes,s['yaw'],None)
        else:
            self.sighting = None
        if mine:
            seen['mine'] = visible_coal(pov, self.minerals)
        confirmed = [k for k,b in seen.items() if not (temporal and k=='hunt') and b and k in self.last and
                     math.dist(self.last[k][:2], b[:2]) <= .12]
        if matched:
            confirmed.insert(0,'hunt')
        self.last = {k:b for k,b in seen.items() if b}
        if confirmed:
            return 'mine' if s['meat'] and 'mine' in confirmed else confirmed[0]
        self.rechecks = self.rechecks + 1 if self.last or self.sighting else 0
        if self.rechecks >= 3:
            self.last.clear()
            self.sighting = None
            self.rechecks = 0
        return None

    def step(self, pov, s):
        if self.last or self.sighting:
            return Proposal('noop', 'confirm')
        if abs(s['pitch']) > 10:
            return Proposal('look_level', 'scan')
        if self.walk:
            self.walk -= 1
            return Proposal('forward_jump', 'explore')
        self.scans += 1
        if self.scans == 6:
            self.walk, self.scans = 5, 0
        return Proposal('turn_right_big', 'scan')


class SurfaceMine(Skill):
    item = 'coal'

    def __init__(self, minerals):
        self.minerals = minerals

    def start(self, s):
        super().start(s)
        self.swings = self.misses = self.places = self.placed_from = 0
        self.bearing = None

    def aligned_rock(self, pov, s):
        # A close textured wall may lose its ore classification after a turn.
        # Never start from stone alone, bridge only a stationary final turn.
        if self.bearing is None:
            return False
        t, pos, yaw, pitch = self.bearing
        if (s['ticks'] - t > 16 or math.dist(pos, (s['x'],s['y'],s['z'])) > .15
                or abs(angle(s['yaw']-yaw)) > 9 or abs(s['pitch']-pitch) > 10):
            return False
        h,w = pov.shape[:2]
        patch = pov[7*h//16:9*h//16,7*w//16:9*w//16].astype(float)
        gray = patch.mean(axis=2)
        rock = (patch.max(axis=2)-patch.min(axis=2) <= 3+.055*gray) & (gray > 7)
        return rock.mean() > .90 and gray.std() > .05*gray.mean()

    def step(self, pov, s):
        if self.placed_from and s['torch'] < self.placed_from:
            return Proposal('noop', 'lit', status=Status.SUCCESS)
        if s['torch']:
            if self.places >= 4:
                return Proposal('noop', 'placement_failed', status=Status.FAILED)
            if self.placed_from:
                self.placed_from = 0
                return Proposal('turn_right_big', 'reposition')
            if s['pitch'] < 45:
                return Proposal('look_down', 'aim_floor')
            self.places += 1
            self.placed_from = s['torch']
            return Proposal('place_torch', 'light')
        if self.pick.gained(s) or s['coal']:
            if s['stick']:
                return Proposal('craft_torch', 'craft_light')
            if s['planks'] >= 2:
                return Proposal('craft_stick', 'craft_light')
            if s['log']:
                return Proposal('craft_planks', 'craft_light')
            return Proposal('noop', 'no_sticks', status=Status.FAILED)
        if not s['wooden_pickaxe']:
            return Proposal('noop', 'no_pickaxe', status=Status.FAILED)
        if s['hand'] != 'wooden_pickaxe':
            return Proposal('equip_pickaxe', 'equip')
        if self.swings == 1:
            return Proposal('chop', 'finish_cut')
        if self.swings >= 2:
            return self.pick.propose('forward')
        box = visible_coal(pov, self.minerals)
        if not box:
            if self.aligned_rock(pov, s):
                return Proposal('chop', 'finish_aim')
            self.misses += 1
            if self.misses >= 3:
                return Proposal('noop', 'lost_ore', status=Status.FAILED)
            return Proposal('noop', 'recheck')
        self.misses = 0
        self.bearing = (s['ticks'],(s['x'],s['y'],s['z']),*direction(box,s))
        turn = Aim.box(s, box)
        if turn:
            return Proposal(turn, 'aim', box)
        if max(box[2:4]) < .15:
            return Proposal('forward', 'approach', box)
        return Proposal('chop', 'cut', box)

    def executed(self, proposal, action):
        super().executed(proposal, action)
        if action == 'chop':
            self.swings += 1
