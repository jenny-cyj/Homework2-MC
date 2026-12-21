"""Route 4 prototype. Use RGB for logs, standard state for crafting and shelter."""
import math
import numpy as np
import cv2
import torch
from mc_rl.agents import MacroAgent
from mc_rl.trunk import trunk_net


def locate(heat):
    """Select a connected trunk region, preferring close targets near the middle."""
    n, regions, stats, centers = cv2.connectedComponentsWithStats((heat > .55).astype(np.uint8))
    best, score = None, 0.
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area < 6 or w < 2 or h < 2:
            continue
        confidence = float(heat[regions == i].max())
        if confidence < .72:
            continue
        u, v = centers[i] / len(heat)
        weight = confidence * min(1., math.sqrt(area/280)) / (1+4*abs(u-.5)+1.5*abs(v-.5))
        if weight > score:
            score = weight
            best = (float(u), float(v), w/len(heat), h/len(heat), confidence,
                    bool((regions[31:34,31:34] == i).any()))
    return best


class Woodland(MacroAgent):
    """One controller for the full day, with separate entry points for skill tests."""
    def __init__(self, weights, task='survive_day'):
        self.detector = trunk_net()
        self.detector.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.detector.eval()
        self.task = task
        super().__init__(task, pov_size=512)

    def reset(self):
        super().reset()
        self.phase = 'search'
        self.target = None
        self.scans = 0
        self.walk = 0
        self.swing = 0
        self.previous = ''
        self.best_logs = 0
        self.since_log = 0
        self.progress = None
        self.lift = 0
        self.shaft = None
        self.dig_tries = 0
        self.seal_tries = 0
        self.recipe_tries = 0
        self.escape = 0

    @torch.inference_mode()
    def detect(self, pov):
        small = cv2.resize(pov, (256, 256), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small).permute(2,0,1).unsqueeze(0).float()/255
        return locate(self.detector(x)[0,0].sigmoid().numpy())

    def choose(self, observation, state):
        self.target = None
        action = self.decide(observation['pov'], state)
        self.previous = action
        return action

    def decide(self, pov, s):
        if s['air'] < 292:
            self.escape = 3
        if self.escape:
            self.phase = 'swim'
            self.escape -= 1
            if s['stuck'] >= 3 and self.escape == 1:
                return 'turn_right_big'
            return 'forward_jump'
        if self.task == 'shelter' or self.shaft is not None:
            return self.shelter(s)
        if self.task == 'survive_day' and (s['ticks'] >= 9000 or s['life'] <= 10):
            return self.shelter(s)
        self.best_logs = max(self.best_logs, s['log'])
        if self.task == 'wood' or self.best_logs < 3:
            return self.harvest(pov, s)
        self.phase = 'craft'
        self.recipe_tries += 1
        if self.recipe_tries <= 36:
            if s['log'] > 0:
                return 'craft_planks'
            if s['stick'] < 1 and s['planks'] >= 2 and not s['wooden_pickaxe']:
                return 'craft_stick'
            if not s['table_near']:
                if s['crafting_table']:
                    if s['failed_places'] >= 2:
                        return 'turn_right_big' if self.recipe_tries % 2 else 'back'
                    return 'place_table'
                if s['planks'] >= 4:
                    return 'craft_table'
            else:
                if self.recipe_tries % 5 == 0 and self.previous in ('craft_sword','craft_pickaxe'):
                    return 'forward'
                if not s['wooden_sword'] and s['planks'] >= 2 and s['stick'] >= 1:
                    return 'craft_sword'
                if not s['wooden_pickaxe'] and s['planks'] >= 3 and s['stick'] >= 2:
                    return 'craft_pickaxe'
                if s['wooden_sword'] and s['hand'] != 'wooden_sword':
                    return 'equip_sword'
        if self.task == 'survive_day':
            return self.shelter(s)
        self.phase = 'idle'
        return 'sneak'

    def harvest(self, pov, s):
        self.phase = 'search'
        self.since_log += 1
        if self.progress != s['log']:
            self.since_log = self.swing = 0
            self.progress = s['log']
            self.walk = 0
        if self.since_log > 28:
            self.since_log = self.swing = self.scans = 0
            self.walk = 4
            return 'turn_right_big'
        if self.walk:
            if abs(s['pitch']) > 16:
                return 'look_level'
            self.walk -= 1
            if s['stuck'] >= 3 and self.previous == 'forward_jump':
                return 'turn_right_big'
            return 'forward_jump'
        self.target = self.detect(pov)
        if self.target is None:
            if self.previous == 'chop':
                # Look beyond a freshly opened gap before leaving the tree.
                if s['pitch'] > -40 and self.swing <= 3:
                    self.lift = 1
                    return 'look_up'
                return 'forward'
            if self.lift:
                self.lift = 0
                return 'look_up'
            if abs(s['pitch']) > 12:
                return 'look_level'
            if self.scans < 5:
                self.scans += 1
                return 'turn_right_big'
            self.scans = 0
            self.walk = 4
            return 'forward_jump'
        self.lift = self.scans = 0
        self.phase = 'aim'
        u, v, width, height, confidence, centered = self.target
        if not centered and abs(u-.5) > .098:
            return 'turn_right' if u > .5 else 'turn_left'
        if not centered and abs(v-.5) > .098 and (width >= .13 or self.swing):
            return 'look_down' if v > .5 else 'look_up'
        if self.swing >= 3 or (width < .175 and abs(s['pitch']) < 32 and s['stuck'] < 2):
            self.phase = 'approach'
            self.swing = 0
            return 'forward_jump' if s['stuck'] or width < .10 else 'forward'
        self.phase = 'chop'
        self.swing += 1
        return 'chop'

    def shelter(self, s):
        self.phase = 'shelter'
        if self.shaft is None:
            self.shaft = s['y']
        if s['sealed'] and s['sky'] < .5:
            self.phase = 'inside'
            return 'sneak'
        if s['wooden_pickaxe'] and s['hand'] != 'wooden_pickaxe':
            return 'equip_pickaxe'
        depth = self.shaft - s['y']
        material = s['dirt'] + s['cobblestone']
        if material and (depth >= 3 or (depth >= 2 and self.dig_tries >= 5)):
            self.seal_tries += 1
            if self.seal_tries <= 8:
                return 'seal_above'
        if self.dig_tries >= 9 or depth >= 6:
            return 'sneak'
        self.dig_tries += 1
        self.seal_tries = 0
        return 'dig_down'
