"""U2: budget work against sunset and choose feasible, visible opportunities."""
import math

from mc_rl.adaptive_aim import AdaptiveAim
from mc_rl.dynamic_safety import ShelterSafety
from mc_rl.hunter import choose_prey
from mc_rl.tasks import SUNSET_TICK
from mc_rl.unified import UnifiedPolicy
from mc_rl.unified_skills import Aim, Proposal, Status, visible_coal


class DayBudget:
    """Retain recent route costs, without constructing a world map."""
    def __init__(self):
        self.coast_until = self.rough_until = self.caution_until = -1
        self.deadline = SUNSET_TICK - 1500
        self.band = 'clear'

    def observe(self, s, terrain, level, reason):
        t = s['ticks']
        if (level == 'emergency' or terrain.mode == 'bank' or terrain.path or terrain.wide
                or terrain.landing > .1 or terrain.open_below or s['y'] < 63):
            self.coast_until = t + 320
        elif reason == 'ledge' or s['life'] <= 14 or s['food'] <= 13:
            self.rough_until = t + 240
        elif level == 'caution':
            self.caution_until = t + 160
        if t <= self.coast_until:
            self.band, reserve = 'hazard', 3000
        elif t <= self.rough_until:
            self.band, reserve = 'rough', 2000
        elif t <= self.caution_until:
            self.band, reserve = 'caution', 1500
        else:
            self.band, reserve = 'clear', 1000
        self.deadline = SUNSET_TICK - reserve - 500


def craft_plan(s, partial):
    """Price remaining recipes in planks, accounting for the nearby table."""
    need_sword = not s['wooden_sword']
    need_pick = not s['wooden_pickaxe']
    if not (need_sword or need_pick):
        return None
    total = 4*s['log'] + s['planks']
    table = 0 if s['table_near'] or s['crafting_table'] else 4
    sticks = need_sword + 2*need_pick
    cost = table + 2*need_sword + 3*need_pick + 2*(s['stick'] < sticks)
    if total >= cost:
        return 'tools'
    if partial and need_sword and total >= table + 2 + 2*(s['stick'] < 1):
        return 'sword'
    if partial and table and total >= table:
        return 'table'
    return None


class Opportunities:
    """Only compare the two optional skills at a decision boundary."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.boxes = {}
        self.tick = -100
        self.waits = 0

    def check(self, explore, pov, s, hunt, mine):
        t = s['ticks']
        boxes, scores = {}, {}
        if hunt:
            box = choose_prey(explore.prey.candidates(pov,.30), s['yaw'], None)
            armed = bool(s['wooden_sword'])
            if box and (armed or (box[4] >= .60 and max(box[2:4]) >= .16
                                  and abs(box[0]-.5) <= .20)):
                boxes['hunt'] = box
                scores['hunt'] = (30 if not s['meat'] else 0) + 5*max(0, 18-s['food'])
        if mine:
            box = visible_coal(pov, explore.minerals)
            if box:
                boxes['mine'] = box
                scores['mine'] = 15 if s['stick'] or s['planks'] >= 2 or s['log'] else 0
        confirmed = []
        for name, box in boxes.items():
            scores[name] += round(20*box[4] + 60*min(.4,max(box[2:4])) - 25*abs(box[0]-.5), 2)
            if (0 < t-self.tick <= 8 and name in self.boxes and
                    math.dist(box[:2],self.boxes[name][:2]) <= .12):
                confirmed.append(name)
        self.tick, self.boxes = t, boxes
        self.waits = self.waits+1 if boxes else 0
        choice = max(confirmed, key=scores.get, default=None)
        if choice or self.waits >= 3:
            self.clear()
        return choice, scores


class DynamicPolicy(UnifiedPolicy):
    """Shared safety and execution with U1. The scheduler alone owns the clock."""
    retire_on_craft_failure = False
    timed_actions = ('wood','craft','explore','hunt','mine')
    wood_patience = 640

    def reset(self):
        super().reset()
        self.budget = DayBudget()
        self.safety = ShelterSafety()
        self.ascent = self.route_retry = None
        self.RETURN_AT = self.budget.deadline
        self.opportunities = Opportunities()
        self.next_scan = self.last_log = 0
        self.surveyed_tools = set()
        self.survey_until = 0
        self.wood_progress = None
        self.craft_goal = self.tree_hint = self.retreat_reason = None
        self.hold = False

    def _observe_terrain(self, terrain, s):
        guarding = (self.active == 'shelter' or self.safety.cover is not None)
        self.safety.observe(s, guarding and terrain.mode != 'water' and not terrain.hot)
        self.air = s['air']
        if self.air >= 292:
            self.ascent = None
        self.budget.observe(s,terrain,self.nav_log['level'],self.nav_log['risk'])
        # Legacy hunt, its extension logic and the repeat-one emitter all read RETURN_AT.
        self.RETURN_AT = self.budget.deadline
        # Latch the retreat even if rescue owns this decision and the risk
        # expires before it hands control back.
        if s['ticks'] >= self.RETURN_AT and not self.withdrawing:
            self.withdrawing, self.retreat_reason = True, 'deadline'
        if s['log'] > self.last_log:
            self.wood_progress = s['ticks']
        self.last_log = s['log']
        self.nav_log.update(budget=self.budget.band, return_at=self.RETURN_AT,
                            remaining=self.RETURN_AT-s['ticks'])
        if self.nav_log['level'] in ('emergency','block') or self.rescue:
            self.opportunities.clear()

    def _escape_observed(self, p, hot, wet, landing):
        if self.air < 292 and not hot:
            # Keep the jump key down until breathing again. If a ceiling
            # prevents ascent, swim sideways out from under it.
            self.rescue.update(swimming=True, reason='swim')
            self.phase = 'surface'
            self.nav_log.update(event='surface', reason='air', jump=True)
            if self.ascent is None or p.y > self.ascent.y + .25:
                self.ascent = p
            blocked = p.t - self.ascent.t
            if blocked >= 32:
                self.ascent = p
                return 'turn_right_big'
            return 'forward_jump' if blocked >= 8 else 'noop'
        return super()._escape_observed(p, hot, wet, landing)

    def _action(self, override, observation, env):
        # Air can fall halfway through a queued rescue scan.
        if self.stage == 'rescue' and self.phase != 'avoid_lava':
            if observation.get('life_stats', {}).get('air', 300) < 292:
                override = dict(override, jump=1)
        return super()._action(override, observation, env)

    def _stop(self, s, status, reason):
        name = self.active
        # Save a direction only. Never replay a swing or walk toward stale geometry.
        if name == 'wood' and status == Status.INTERRUPTED and reason in ('eat','blocked'):
            c = self.skills['wood'].controller
            if c.heading is not None:
                self.tree_hint = (s['ticks'],s['x'],s['y'],s['z'],c.heading)
        if reason in ('swim','air','lava','damage','shelter'):
            self.tree_hint = None
        super()._stop(s,status,reason)
        if name == 'craft' and status == Status.FAILED:
            self.ready['craft'] = s['ticks'] + 320
        if name == 'hunt' and not s['wooden_sword']:
            self.ready['hunt'] = s['ticks'] + 480
        self.opportunities.clear()

    def _finish(self, s):
        name, t = self.active, s['ticks']
        if not name:
            return
        skill = self.skills[name]
        elapsed = t - skill.start_tick
        if name == 'hunt':
            if skill.pick.gained(s):
                self._stop(s, Status.SUCCESS, 'meat')
            elif skill.expired(s) or (not s['wooden_sword'] and elapsed >= 160):
                self._stop(s, Status.FAILED, 'timeout')
        elif name == 'mine':
            lighting = s['coal'] or s['torch'] or skill.placed_from
            if elapsed >= (480 if lighting else self.limits['mine']):
                self._stop(s, Status.FAILED, 'timeout')
        elif name == 'craft':
            done = dict(tools=s['wooden_sword'] and s['wooden_pickaxe'],
                        sword=s['wooden_sword'], table=s['crafting_table'])
            if done[self.craft_goal]:
                self._stop(s, Status.SUCCESS, self.craft_goal)
            elif elapsed >= self.limits['craft']:
                self._stop(s, Status.FAILED, 'timeout')
        elif name == 'eat':
            if s['food'] > skill.before or s['meat'] < self.meat_before:
                self._stop(s, Status.SUCCESS, 'ate')
            elif not s['meat'] or elapsed >= self.limits['eat']:
                self._stop(s, Status.FAILED, 'meal_failed')

    def _switch(self, name, s, reason):
        if self.active != name:
            if self.active:
                success = (self.active == 'wood' and name == 'craft' or
                           self.active == 'explore' and name in ('hunt','mine'))
                self._stop(s, Status.SUCCESS if success else Status.INTERRUPTED, reason)
            self._start_skill(name,s,reason)
            if name == 'eat':
                self.meat_before = s['meat']
            if name == 'wood' and self.wood_progress is None:
                self.wood_progress = s['ticks']
            self.opportunities.clear()
        self.stage = name
        self.nav_log['schedule'] = reason

    def _wood_stalled(self, t):
        # Allow one last short cut when the search clock expires mid-swing.
        swinging = self.active == 'wood' and self.skills['wood'].controller.swing
        patience = self.wood_patience + (96 if swinging else 0)
        return self.wood_progress is not None and t - self.wood_progress >= patience

    def _schedule(self, pov, s):
        self.hold = False
        t = s['ticks']
        left = self.RETURN_AT - t
        self._finish(s)
        self.route_retry = self.safety.try_escape(self, s, left)
        if self.route_retry:
            return self._switch('shelter', s, 'route_retry')
        if t < self.safety.defend_until:
            self.withdrawing, self.retreat_reason = True, 'damage'
            return self._switch('shelter', s, 'defend')
        if not self.withdrawing:
            if self.retired or s['life'] <= 10:
                self.retreat_reason = self.risk_reason or 'health'
            elif s['food'] <= 10 and not s['meat']:
                self.retreat_reason = 'hunger'
            elif s['meat'] >= 2 and (self.lit or not self.mining_enabled):
                self.retreat_reason = 'stocked'
            self.withdrawing = bool(self.retreat_reason)
        if self.withdrawing and not self.retreat_reason:
            self.retreat_reason = self.risk_reason or ('damage' if s['damage_recent'] >= 3 else 'safety')
        inside = self.safety.secure(t)
        can_eat = (s['meat'] and s['food'] < 20 and t >= self.ready['eat']
                   and (inside or (not self.withdrawing and left >= 64)))
        if can_eat:
            return self._switch('eat',s,'eat')
        if s['food'] <= 10 and not self.withdrawing:
            self.withdrawing, self.retreat_reason = True, 'hunger'
        if self.withdrawing:
            return self._switch('shelter',s,self.retreat_reason)

        if self.active in ('craft','mine','hunt'):
            return self._switch(self.active,s,'committed')
        light = s['torch'] or (s['coal'] and (s['stick'] or s['planks'] >= 2 or s['log']))
        if self.mining_enabled and not self.lit and light and t >= self.ready['mine'] and left >= 96:
            return self._switch('mine',s,'inventory')

        c = self.skills['wood'].controller
        plan = craft_plan(s, partial=left <= 400 or (t >= 4000 and self._wood_stalled(t)))
        if plan and t >= self.ready['craft'] and left >= (144 if plan=='tools' else 64):
            self.craft_goal = plan
            return self._switch('craft',s,'materials')

        need_sticks = self.mining_enabled and not self.lit and s['coal'] and not light
        search = s['wooden_sword'] and s['wooden_pickaxe'] and not need_sticks
        working = self.active=='wood' and (c.column is not None or c.heading is not None)
        if left < 160 and not working:
            self.withdrawing, self.retreat_reason = True, 'no_window'
            return self._switch('shelter',s,'no_window')
        hunt = (s['meat'] < 2 and t >= self.ready['hunt'] and left >= 240 and
                (s['wooden_sword'] or (not s['meat'] and s['life'] >= 16
                                      and self.nav_log['level']=='clear')))
        mine = (self.mining_enabled and not self.lit and not s['coal'] and s['wooden_pickaxe']
                and t >= self.ready['mine'] and left >= 280)
        # A newly usable tool earns one short panorama before returning to
        # wood. A frontal view alone can miss ore visible from an angle.
        single = 'sword' if s['wooden_sword'] and hunt else 'pick' if mine else None
        if not search and single and not working and not need_sticks and not self.tree_hint:
            if single not in self.surveyed_tools:
                self.surveyed_tools.add(single)
                self.survey_until = t + 48
            search = t < self.survey_until or (self.active == 'explore' and bool(self.opportunities.boxes))
        self._switch('explore' if search else 'wood',s,'search' if search else 'materials')
        # Sample opportunistic targets sparingly during wood search. Confirm
        # from a stationary second frame, never interrupt an active tree cut.
        if (working or not (hunt or mine) or abs(s['pitch']) > 10 or
                self.nav_log['level']=='block' or self.tree_hint is not None):
            self.opportunities.clear()
            return
        if not search and not self.opportunities.boxes and t < self.next_scan:
            return
        self.next_scan = t + 48
        choice,scores = self.opportunities.check(self.skills['explore'],pov,s,hunt,mine)
        self.nav_log['scores'] = scores
        if choice:
            return self._switch(choice,s,'confirmed')
        self.hold = bool(self.opportunities.boxes)

    def _propose(self, skill, pov, s):
        if self.active == 'shelter':
            return self.route_retry or self.safety.propose(skill, pov, s)
        if self.hold:
            return Proposal('noop','confirm')
        if self.active == 'craft':
            if self.craft_goal == 'table':
                return Proposal('craft_table' if s['planks'] >= 4 else 'craft_planks', 'craft')
            sticks = int(not s['wooden_sword'])
            if self.craft_goal == 'tools' and not s['wooden_pickaxe']:
                sticks += 2
            if not s['log'] and s['stick'] < sticks and s['planks'] >= 2:
                return Proposal('craft_stick', 'craft')
        if self.active == 'wood':
            c = skill.controller
            if self.tree_hint:
                t,x,y,z,heading = self.tree_hint
                if (s['ticks']-t <= 192 and abs(s['y']-y)<1 and math.hypot(s['x']-x,s['z']-z)<3
                        and self.nav_log['level']=='clear'):
                    turn = Aim.horizontal(s,heading)
                    if turn:
                        return Proposal(turn,'recheck_tree')
                self.tree_hint = None
            if self._wood_stalled(s['ticks']):
                self.wood_progress = s['ticks']
                return Proposal(c.recover(s),'relocate')
        return super()._propose(skill,pov,s)


class DynamicDay(DynamicPolicy, AdaptiveAim):
    pass
