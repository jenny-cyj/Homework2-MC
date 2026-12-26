"""Opt-in unified daytime agent. The archived submission stays independent."""
from collections import deque
from pathlib import Path

from mc_rl.adaptive_aim import AdaptiveAim, BrakingAim
from mc_rl.day_navigation import MOVES, Step, stuck_reason
from mc_rl.day_safety import GroundView
from mc_rl.day_vision import DayVision
from mc_rl.features import snapshot
from mc_rl.graded_agent import grade
from mc_rl.mining import mineral_boxes
from mc_rl.prey_guard import GuardedPrey
from mc_rl.rule_motion import Goal
from mc_rl.unified_skills import (Aim, Craft, Eat, Explore, Hunt, Proposal, Shelter,
                                  Status, SurfaceMine, Wood)


class UnifiedPolicy:
    """Share B's rescue, N2 arbitration, motion feedback and fast command emitter."""
    limits = dict(mine=360, eat=160, craft=480)
    yaw_correction = staticmethod(Aim.tracking)

    def __init__(self, trunk, prey, minerals=mineral_boxes, *, mining=True):
        self.mining_enabled = mining
        self.skills = dict(wood=Wood(trunk), craft=Craft(trunk), eat=Eat(trunk, prey),
                           shelter=Shelter(trunk, prey), hunt=Hunt(self),
                           explore=Explore(prey, minerals), mine=SurfaceMine(minerals))
        super().__init__(trunk, prey)

    def reset(self):
        super().reset()
        for skill in self.skills.values():
            skill.reset()
        self.active = self.proposal = None
        self.events = deque(maxlen=128)
        self.ready = dict.fromkeys(self.skills, 0)
        self.lit = self.withdrawing = False
        self.blocks_in_row = self.egress = 0
        self.stage = 'start'
        self.interrupted_queue = None

    def __call__(self, observation, env):
        # Long swing / eat / dig macros must yield to drowning or new damage.
        if env is self._env and self.queue and self.stage != 'rescue':
            now = snapshot(observation, self.mem)
            tick = self.mem.ticks - len(self.queue)
            if now['air'] < 292:
                self.interrupted_queue = 'air'
            elif now['life'] < self.prev_state['life']:
                self.interrupted_queue = 'damage'
            elif self.active in ('hunt','mine') and tick >= self.RETURN_AT:
                self.interrupted_queue = 'return'
            elif (self.pending in ('chop','dig_down') and len(self.queue) % 8 == 0
                  and GroundView(observation['pov']).lava()):
                self.interrupted_queue = 'lava'
            if self.interrupted_queue:
                self.mem.ticks -= len(self.queue)
                self.queue.clear()
        return super().__call__(observation, env)

    def _stop(self, s, status, reason):
        if self.active is None:
            return
        name = self.active
        self.skills[name].stop(status)
        self.events.append((s['ticks'], name, status.value, reason))
        if name in ('hunt','mine','eat'):
            self.ready[name] = s['ticks'] + (40 if status == Status.SUCCESS else 160)
        if name == 'mine' and status == Status.SUCCESS:
            self.lit = True
        if name == 'craft' and status == Status.FAILED:
            self.withdrawing = True
        self.active = None
        self._cancel_stride()
        self.motion_policy.reset()
        self.yielding = None
        self.blocks_in_row = 0

    def _start_skill(self, name, s, reason):
        self.stage = self.active = name
        self.skills[name].start(s)
        self.events.append((s['ticks'], name, 'running', reason))

    def _schedule(self, pov, s):
        t = s['ticks']
        tools = bool(s['wooden_pickaxe'] and s['wooden_sword'])
        name = self.active
        current = self.skills.get(name)
        craftable = s['log'] >= 3 or (s['planks'] >= 5 and
                                     (s['table_near'] or s['crafting_table'] or s['planks'] >= 9))
        if (name == 'wood' and (craftable or tools) or
                name == 'craft' and tools or name == 'hunt' and current.pick.gained(s) or
                name == 'eat' and s['food'] > current.before):
            self._stop(s, Status.SUCCESS, 'observed')
        elif (name in self.limits and t-current.start_tick >= self.limits[name] or
              name == 'hunt' and current.expired(s)):
            self._stop(s, Status.FAILED, 'timeout')
        elif name == 'eat' and not s['meat']:
            self._stop(s, Status.FAILED, 'out_of_food')

        no_window = tools and self.active in (None,'explore') and self.RETURN_AT-t < 160
        if (self.retired or s['life'] <= 10 or s['food'] <= 10 or t >= self.RETURN_AT or no_window or
                (not tools and t >= self.WOOD_LIMIT and name != 'craft' and not craftable)):
            self.withdrawing = True
        inside = s['sealed'] and s['sky'] < .5
        meal = (s['meat'] and s['food'] < 20 and t >= self.ready['eat']
                and (inside or not self.withdrawing))
        priority = 'eat' if meal else 'shelter' if self.withdrawing else None
        if priority and self.active != priority:
            self._stop(s, Status.INTERRUPTED, priority)
            self._start_skill(priority, s, 'priority')
        if (self.mining_enabled and self.active in (None, 'explore') and tools and (s['coal'] or s['torch'])
                and not self.lit and t >= self.ready['mine']):
            self._stop(s, Status.SUCCESS, 'inventory')
            self._start_skill('mine', s, 'inventory')
        if self.active is None:
            if tools:
                self._start_skill('explore', s, 'resources')
            else:
                self._start_skill('craft' if craftable else 'wood', s, 'tools')
        if self.active == 'explore':
            hunt = s['meat'] < 2 and t >= self.ready['hunt']
            mine = self.mining_enabled and not self.lit and t >= self.ready['mine']
            if (self.lit or not self.mining_enabled) and s['meat'] >= 2:
                self._stop(s, Status.SUCCESS, 'stocked')
                self.withdrawing = True
                self._start_skill('shelter', s, 'stocked')
            elif abs(s['pitch']) <= 12:
                choice = self.skills['explore'].survey(pov, s, hunt, mine)
                if choice:
                    self._stop(s, Status.SUCCESS, 'confirmed')
                    self._start_skill(choice, s, 'confirmed')
                    if choice == 'hunt' and getattr(self.prey,'small_prey',False) is True:
                        self.prey.handoff = (t,self.skills['explore'].last['hunt'])
        self.stage = self.active

    def navigation_stage(self):
        return True

    def seek_shelter(self, pov, s):
        # Legacy hunt may request retirement. Only the shelter skill owns a shaft.
        self.withdrawing = True
        return 'noop'

    def _goal(self, action, s):
        if self.stage == 'rescue':
            return Goal('escape')
        if self.phase == 'pickup':
            return Goal('pickup', lock=self.lock)
        if self.active == 'hunt':
            goal = super()._goal(action, s)
            if goal:
                return goal
        offset = self.target[0]-.5 if self.target is not None else 0.
        return Goal(self.active, offset, far=action=='forward_jump')

    def _safe_action(self, pov, s, p, terrain, level, reason):
        action = self.proposal.action
        self.nav_log['proposed'] = action
        if action == 'back':
            # No rear camera. Reorient for another placement attempt.
            self.phase = 'check_back'
            return 'turn_right_big'
        if action in MOVES or action == 'sprint_jump':
            if self.depth_gate is not None:
                check = self.depth_gate.check(pov, p, action, level, reason)
                self.nav_log['depth'] = check
                if check.get('verdict') == 'block':
                    level, reason = 'block', 'ledge'
                elif check.get('verdict') == 'inspect' and level != 'block':
                    self._cancel_stride()
                    self.phase = 'check_ground'
                    return 'look_down'
            return self._arbitrate(s, p, action, terrain, level, reason)
        if action == 'dig_down' or (action == 'chop' and (self.active == 'mine' or p.pitch > 30)):
            # Looking at the floor is deliberate only for the shelter shaft.
            danger = terrain.path or terrain.wide or terrain.landing > .10 or terrain.open_below
            vertical = action == 'dig_down' and reason == 'blind' and p.pitch >= 60
            if danger or (level == 'block' and self.active != 'wood' and not vertical):
                if self.active == 'shelter':
                    c = self.skills['shelter'].controller
                    c.shaft = c.settled = None
                    c.dig_tries, c.inland = 0, 4
                return self._divert(s, terrain, 'unsafe_cut')
        return action

    def decide(self, pov, s):
        self.nav_log, self.probe_log = {}, {}
        self.proposal = self.shift = None
        p = Step.here(s)
        last = self.trail[-1] if self.trail else None
        terrain = self.sensor(pov, s, p, last, self.water_state, self._range(self.motion(p,last)))
        p.swimming = terrain.mode == 'water' or s['air'] < 292
        p.score, p.side_lanes = terrain.score, terrain.lanes
        level, reason = grade(terrain, p)
        if p.swimming and not terrain.hot:
            level, reason = 'emergency', 'swim'
        self.nav_log.update(mode=terrain.mode, level=level, risk=reason)
        if (s['damage_recent'] >= 3 and not self.withdrawing) or self.interrupted_queue:
            self._stop(s, Status.INTERRUPTED, self.interrupted_queue or 'damage')
            if s['damage_recent'] >= 3:
                self.withdrawing = True
            self.interrupted_queue = None
        if self.rescue is None and not terrain.hot:
            stuck = None
            if self.active in ('wood','explore','hunt','mine') and self.lock is None and p.t >= self.retry_at:
                stuck = stuck_reason(self.trail, p, self.min_move_ticks)
            if p.swimming or stuck:
                self._start(p, 'swim' if p.swimming else stuck)
        if terrain.hot or self.rescue is not None:
            self._stop(s, Status.INTERRUPTED, 'lava' if terrain.hot else self.rescue['reason'])
            self.stage = 'rescue'
            self._cancel_stride()
            if terrain.hot:
                self.rescue = None
                self.egress = 3
                action = self._divert(s, terrain, 'lava')
            else:
                self.egress = 0
                action = self._escape_observed(p, False, terrain.wide or terrain.path, terrain.escape_wet)
                if action in MOVES and not p.swimming and level == 'block':
                    action = self._retry(p)
        elif self.egress:
            # Otherwise the very next survey turn can put the same lava pool
            # back on screen. Recheck each stride in the new direction.
            self.stage, self.phase = 'rescue', 'leave_heat'
            self.egress -= 1
            self.proposal = Proposal('forward', self.phase)
            action = self._safe_action(pov, s, p, terrain, level, reason)
        else:
            self._schedule(pov, s)
            skill = self.skills[self.active]
            self.proposal = skill.step(pov, s)
            self.phase, self.target = self.proposal.phase, self.proposal.target
            action = self._safe_action(pov, s, p, terrain, level, reason)
            skill.executed(self.proposal, action)
            blocked = (self.proposal.action in MOVES and action not in MOVES or
                       self.proposal.action in ('chop','dig_down') and self.proposal.action != action)
            if blocked:
                self.blocks_in_row += 1
            elif action in MOVES:
                self.blocks_in_row = 0
            if self.proposal.status != Status.RUNNING:
                self._stop(s, self.proposal.status, self.phase)
            elif blocked and self.active == 'mine' and self.proposal.phase in ('finish_cut','pickup'):
                # A turn invalidates a continuous cut and the drop direction.
                self._stop(s, Status.BLOCKED, reason or 'lost_heading')
            elif self.active == 'shelter' and self.phase == 'inside' and skill.status == Status.RUNNING:
                skill.status = Status.SUCCESS
                self.events.append((p.t, 'shelter', 'success', 'sealed'))
            elif self.blocks_in_row >= 3 and self.active in ('hunt','mine'):
                self._stop(s, Status.BLOCKED, reason or 'no_progress')
        p.phase, p.action = self.phase, action
        self.trail.append(p)
        return action


class UnifiedDay(UnifiedPolicy, AdaptiveAim):
    pass


class ControlledHuntDay(UnifiedPolicy, BrakingAim):
    """Approach on foot while leaving climbs and terrain checks to navigation."""
    aim_tolerance = .06
    swing_tolerance = .17
    vertical_bias = .07

    def _goal(self, action, s):
        goal = super()._goal(action, s)
        if goal and goal.skill == 'chase' and goal.far and not goal.elevated:
            return Goal('chase', goal.offset, lock=goal.lock)
        return goal


def build_unified(weights=None, *, device='cpu', minerals=mineral_boxes, sam=False, depth=False,
                  mining=True, prey_verifier=None, prey_recall=False, prey_surface=False,
                  pig_palette=None, controlled_hunt=False):
    if pig_palette is not None and not prey_surface:
        raise ValueError('pig_palette requires prey_surface=True')
    if prey_surface and not prey_recall:
        raise ValueError('prey_surface requires prey_recall=True')
    if prey_recall and prey_verifier is None:
        raise ValueError('prey_recall requires prey_verifier weights')
    if (sam or depth) and device != 'cuda':
        raise ValueError('SAM and depth require CUDA')
    if sam and controlled_hunt:
        raise ValueError("controlled_hunt requires the RGB controller")
    cls = ControlledHuntDay if controlled_hunt else UnifiedDay
    if sam:
        from mc_rl.graph_aim import GraphAim

        class UnifiedGraph(UnifiedPolicy, GraphAim):
            pass
        cls = UnifiedGraph
    folder = Path(weights) if weights else Path(__file__).resolve().parents[1]/'weights'
    detector = DayVision(folder/'prey.torchscript', device=device)
    if pig_palette is not None:
        from mc_rl.prey_pig import PigPrey
        prey = PigPrey(detector,prey_verifier,pig_palette)
        prey.follow_near = controlled_hunt
    elif prey_surface:
        from mc_rl.prey_surface import TerrainAwarePrey
        prey = TerrainAwarePrey(detector, prey_verifier)
    elif prey_verifier is not None:
        from mc_rl.prey_verify import RecallPrey, VerifiedPrey
        prey = (RecallPrey if prey_recall else VerifiedPrey)(detector, prey_verifier)
    else:
        prey = GuardedPrey(detector)
    agent = cls(DayVision(folder/'trunk.torchscript', device=device), prey, minerals, mining=mining)
    if depth:
        from mc_rl.depth_gate import load_depth
        agent.depth_gate = load_depth()
    return agent
