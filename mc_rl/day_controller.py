"""Route 4 survival policy. Decisions use RGB and public avatar state only."""
from mc_rl.forager import Forager, water_ahead
from mc_rl.hunter import Hunter
from mc_rl.tasks import TASK_INDEX
from mc_rl.woodland_v2 import exposed_drop
from mc_rl.woodland_v6 import WoodlandV6


class DayController(Forager):
    external_navigation = False
    WOOD_LIMIT = 4000
    RETURN_AT = 8000

    def __init__(self, trunk, prey, task='survive_day'):
        if task not in ('nightfall', 'survive_day'):
            raise ValueError(task)
        super().__init__(trunk, prey)
        self.task = task
        self.task_index = TASK_INDEX[task]

    def reset(self):
        super().reset()
        self.stage = 'wood'
        self.retired = False
        self.settled = None
        self.relocations = self.water_turns = self.meal_attempts = 0
        self.cooldown = 0

    def decide(self, pov, s):
        t = s['ticks']
        # Once committed to shelter, never resume pursuit, even after eating.
        if (t >= self.RETURN_AT or s['life'] <= 10 or s['food'] <= 10 or
                self.shaft is not None or (self.hunting and s['meat'] >= 2)):
            self.retired = True
        if s['air'] < 292:
            self.escape = 3
            self.settled = None
            self.forget()
        if self.escape:
            self.stage = self.phase = 'surface'
            self.escape -= 1
            if s['stuck'] >= 3 and self.previous == 'forward_jump':
                return 'turn_right_big'
            return 'forward_jump'

        inside = s['sealed'] and s['sky'] < .5
        if (s['meat'] and s['food'] < 20 and t >= self.cooldown
                and (inside or self.shaft is None and t < self.RETURN_AT)):
            if self.meal_attempts < 6:
                self.stage = 'eat'
                self.meal_attempts += 1
                return Forager.decide(self, pov, s)
            self.cooldown = t + 240
        self.meal_attempts = 0
        if self.retired:
            return self.seek_shelter(pov, s)

        tools = s['wooden_pickaxe'] and s['wooden_sword']
        if not self.hunting and not tools and self.recipe_tries < 36:
            if t < self.WOOD_LIMIT or max(self.best_logs, s['log']) >= 3:
                self.stage = 'craft' if max(self.best_logs, s['log']) >= 3 else 'wood'
                action = WoodlandV6.decide(self, pov, s)
                if self.shaft is not None:
                    self.retired = True
                    self.stage = 'shelter'
                if self.phase != 'idle':
                    return action
            elif s['log'] or (s['planks'] >= 4 and not s['crafting_table']):
                # Salvage a workbench on a map where we couldn't finish both tools.
                self.stage = self.phase = 'craft'
                self.recipe_tries += 1
                return 'craft_planks' if s['log'] else 'craft_table'

        if not self.hunting:
            self.hunting = True
            self.last_xz = self.second_turn = None
            self.no_progress = self.detour = self.slow_steps = 0
            self.best_distance = s['dist']
        self.stage = 'hunt'
        action = Hunter.decide(self, pov, s)
        if not self.external_navigation and action in ('forward', 'forward_jump') and abs(s['pitch']) <= 12:
            if water_ahead(pov) or (s['y'] >= 76 and exposed_drop(pov)):
                # At a shore abandon the target instead of chasing it into water.
                self.forget()
                self.phase = 'bank'
                self.avoid = 2
                self.water_turns += 1
                if self.water_turns >= 6:
                    self.retired = True
                return 'turn_right_big'
            self.water_turns = 0
        return action

    def seek_shelter(self, pov, s):
        if self.shaft is None:
            self.stage = self.phase = 'site'
            self.forget()
            # Stop horizontal drift and let a final jump or fall finish before
            # recording the shaft mouth. Check the ground in the downward view.
            pos = (s['x'], s['y'], s['z'])
            still = self.settled and max(abs(a-b) for a,b in zip(pos, self.settled)) < .06
            self.settled = pos
            if s['pitch'] < 55:
                return 'look_down'
            if not still:
                return 'sneak'
            if water_ahead(pov) and self.relocations < 12:
                self.relocations += 1
                self.phase = 'relocate'
                return 'turn_right_big' if self.relocations % 3 == 1 else 'forward_jump'
        self.stage = 'shelter'
        action = self.shelter(s)
        if self.phase == 'inside':
            self.stage = 'inside'
        return action
