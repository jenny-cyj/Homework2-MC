"""U2 survival state that must outlive skill interruptions, including meals."""
import math

from mc_rl.day_safety import GroundView
from mc_rl.unified_skills import Proposal


class ShelterSafety:
    def __init__(self):
        self.last_hp = None
        self.cover = None
        self.invalid_seals = 0
        self.defend_until = self.next_retry = 0
        self.turn_after_attack = False
        self.escape_origin = None
        self.escape_until = self.attempts = 0

    def observe(self, s, sheltering):
        t = s['ticks']
        hit = self.last_hp is not None and s['life'] < self.last_hp
        self.last_hp = s['life']
        if hit and sheltering and s['air'] >= 292:
            if t >= self.defend_until:
                self.turn_after_attack = False
            self.defend_until = t + 96
            self.next_retry = 0
            self.escape_origin = None
        pos = s['x'], s['y'], s['z']
        # sealed is a cumulative placement counter. It stays positive even if
        # the agent has been knocked out of its original shaft.
        if self.cover and (s['sky'] >= .5 or math.dist(pos, self.cover[0]) > .8 or s['air'] < 292):
            self.invalid_seals = s['sealed']
            self.cover = None
        if t < self.defend_until:
            self.invalid_seals = s['sealed']
            self.cover = None
        elif s['sealed'] > self.invalid_seals and s['sky'] < .5 and s['air'] >= 300:
            if self.cover is None:
                self.cover = pos, t

    def secure(self, t):
        return self.cover is not None and t - self.cover[1] >= 40

    def try_escape(self, agent, s, left):
        """Give an early dry-route failure a bounded chance to leave the pocket."""
        t = s['ticks']
        if self.escape_origin is None and not (agent.retired and agent.risk_reason == 'no_dry_route'):
            return None
        if (agent.withdrawing or left < 640 or s['life'] <= 14 or s['food'] <= 10
                or s['damage_recent'] >= 1 or s['air'] < 300 or s['sealed']):
            self.escape_origin = None
            return None
        first = self.escape_origin is None
        if first:
            if self.attempts >= 2:
                return None
            self.attempts += 1
            self.escape_origin = s['x'], s['z']
            self.escape_until = t + 160
        clear = agent.nav_log['level'] == 'clear'
        if (clear and agent.nav_log['mode'] == 'land'
                and math.dist(self.escape_origin, (s['x'], s['z'])) >= 3):
            self.escape_origin = agent.last_failure = agent.risk_reason = None
            agent.retired = False
            agent.nav_log['route_recovered'] = True
            return None
        if t >= self.escape_until:
            self.escape_origin = None
            return None
        if abs(s['pitch']) > 12:
            action = 'look_level'
        elif not clear or first or (s['stuck'] >= 2 and agent.pending == 'forward_jump'):
            action = 'turn_' + agent._control_terrain.clearer + '_big'
        else:
            action = 'forward_jump'
        return Proposal(action, 'route_retry')

    def propose(self, skill, pov, s):
        t = s['ticks']
        c = skill.controller
        if t < self.defend_until:
            # Face successive sectors. Do not walk blindly on a shore or keep
            # eating through damage. Water and lava rescue run before this.
            if abs(s['pitch']) > 12:
                action = 'look_level'
            elif s['wooden_sword'] and s['hand'] != 'wooden_sword':
                action = 'equip_sword'
            else:
                action = 'turn_right_big' if self.turn_after_attack else 'attack'
                self.turn_after_attack = not self.turn_after_attack
            return Proposal(action, 'defend')
        if self.cover:
            return Proposal('sneak', 'inside' if self.secure(t) else 'verify_cover')
        p = skill.step(pov, dict(s, sealed=0))
        if p.phase == 'hold_site' and t >= self.next_retry:
            # A known wet site remains forbidden at night. Alternate short
            # search bursts with pauses, using the ordinary movement arbiter.
            self.next_retry = t + 128
            c.settled = None
            c.site_steps = 0
            c.inland = 6
            c.turn = GroundView(pov).turn()
            return Proposal(c.turn, 'site_retry')
        return p
