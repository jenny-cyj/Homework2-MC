"""Route 4: search for trunks, approach them, and relocate on failure."""
import math

from mc_rl.woodland_v2 import WoodlandV2, exposed_drop


class WoodlandV3(WoodlandV2):
    """Use the same harvest routine for wood and the early game of longer tasks."""

    def reset(self):
        super().reset()
        self.approach_from = None
        self.blocked_moves = 0
        self.swings_without_log = 0
        self.missed_views = 0
        self.relocating = 0

    def recover(self, s):
        """Leave a failed approach before allowing the detector to lock on again."""
        self.phase = 'recover'
        self.blocks.append((s['x'], s['z'], s['yaw']))
        self.relocating = 3
        self.scans = self.walk = self.swing = self.missed_views = 0
        self.since_log = self.swings_without_log = self.blocked_moves = 0
        self.detour = 3
        self.last_xz = None
        return self.turn_away(s, 60)

    def travel(self, pov, s):
        if abs(s['pitch']) > 12:
            self.phase = 'level'
            return 'look_level'
        # Reuse the tested exploration policy, including its ledge and loop guards.
        action = self.explore(pov, s)
        if action == 'forward_jump':
            self.walk = max(0, self.walk - 1)
            self.relocating = max(0, self.relocating - 1)
        return action

    def approach(self, pov, s, target):
        """One camera or movement command. Return None when in swinging range."""
        u, v, width, _, _, centered = target
        self.phase = 'aim'
        if not centered and abs(u - .5) > .098:
            return 'turn_right' if u > .5 else 'turn_left'
        if not centered and abs(v - .5) > .098 and (width >= .13 or self.swing):
            if v < .5 and s['pitch'] > -88:
                return 'look_up'
            if v > .5 and s['pitch'] < 88:
                return 'look_down'
        # A narrow log high above the player can still be in reach. Only use
        # apparent width as a distance cue near eye level.
        far = width < .25 and abs(s['pitch']) < 32
        if not far and self.swing < 3:
            return None
        if self.blocked_moves >= 2:
            if centered and self.swing < 3:
                return None
            return self.recover(s)
        if s['y'] >= 76 and abs(s['pitch']) < 10 and exposed_drop(pov):
            return self.recover(s)
        self.approach_from = s['x'], s['z']
        self.phase = 'approach'
        self.swing = 0
        return 'forward_jump' if self.blocked_moves or width < .11 else 'forward'

    def harvest(self, pov, s):
        if self.progress != s['log']:
            self.progress = s['log']
            self.since_log = self.swings_without_log = self.swing = 0
            self.blocked_moves = self.relocating = self.walk = self.scans = 0
            self.no_progress = self.slow_steps = 0
            self.best_distance = s['dist']
            self.second_turn = self.last_xz = None

        if self.approach_from is not None:
            x, z = self.approach_from
            self.approach_from = None
            moved = math.hypot(s['x'] - x, s['z'] - z)
            self.blocked_moves = self.blocked_moves + 1 if moved < .25 else 0

        if self.relocating or self.second_turn:
            return self.travel(pov, s)
        self.since_log += 1
        if self.since_log > 32 or self.swings_without_log >= 7:
            return self.recover(s)

        self.target = self.detect(pov)
        if self.target is not None:
            self.walk = self.scans = self.missed_views = 0
            self.last_xz = None
            action = self.approach(pov, s, self.target)
            if action is not None:
                return action
            self.phase = 'chop'
            self.swing += 1
            self.swings_without_log += 1
            return 'chop'

        # Immediately after breaking a log check the next block above the gap.
        self.missed_views += 1
        if self.previous == 'chop' and s['pitch'] > -65:
            self.phase = 'inspect'
            return 'look_up'
        if self.previous == 'look_up' and self.missed_views == 2 and s['pitch'] > -65:
            self.phase = 'inspect'
            return 'look_up'
        if abs(s['pitch']) > 12:
            self.phase = 'level'
            return 'look_level'
        if self.walk:
            return self.travel(pov, s)
        if self.scans < 5:
            self.phase = 'scan'
            self.scans += 1
            return 'turn_right_big'
        self.scans = self.swing = self.blocked_moves = 0
        self.walk = 5
        return self.travel(pov, s)
