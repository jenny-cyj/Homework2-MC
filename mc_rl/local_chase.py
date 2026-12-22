"""Optional visible-prey policy. All moves still pass through SafetyDay.decide."""
import numpy as np
import torch
from torch import nn

from mc_rl.chase_features import ACTIONS, FEATURES, chase_features
from mc_rl.bank_memory import MemoryDay


def network():
    return nn.Sequential(nn.Linear(len(FEATURES),32), nn.ReLU(), nn.Linear(32,32),
                         nn.ReLU(), nn.Linear(32,len(ACTIONS)))


class PursuitDay(MemoryDay):
    """Shared rule-only control for the next BC comparison."""

    def reset(self):
        super().reset()
        self.sightings = []
        self.retry_site_at = None
        self.site_retries = 0

    def seek_shelter(self, pov, s):
        action = super().seek_shelter(pov,s)
        if self.phase != 'hold_site':
            self.retry_site_at = None
            return action
        # A failed search at the shore should not become an all-day wait.
        # Reopen one bounded search at a time, without overriding wet/lava checks.
        if self.retry_site_at is None:
            self.retry_site_at = s['ticks'] + 80
        if s['ticks'] < self.retry_site_at or s['ticks'] >= 11200:
            return action
        self.site_retries += 1
        self.retry_site_at = self.settled = None
        self.site_steps = 0
        self.phase = 'site_retry'
        self.turn = 'turn_right_big' if self.turn == 'turn_left_big' else 'turn_left_big'
        self.inland = 7 + self.site_retries % 4
        return self.turn

    def chase(self, s, box):
        # A stationary box that disappears on each tilt can be a nearby block.
        # Count only interrupted locks, never consecutive frames of a stable animal.
        x, z, tick = s['x'], s['z'], s['ticks']
        self.sightings = [(a,b,t,u,v) for a,b,t,u,v in self.sightings
                          if tick-t<=96 and (x-a)**2+(z-b)**2<.25]
        if self.sightings and tick-self.sightings[-1][2] > 8:
            similar = sum(abs(u-box[0])<.04 and abs(v-box[1])<.04
                          for _,_,_,u,v in self.sightings)
            if similar >= 2 and self.previous == 'look_level':
                self.sightings.clear()
                self.forget()
                self.avoid, self.detour, self.scan_left = 5, 7, 0
                self.phase = 'stale_lock'
                return self.turn_away(s,60)
        self.sightings.append((x,z,tick,*box[:2]))
        return self.choose_pursuit(s,box)

    def choose_pursuit(self, s, box):
        return super().chase(s,box)


class LocalChaseDay(PursuitDay):
    def __init__(self, trunk, prey, predictor, threshold=.65):
        super().__init__(trunk,prey)
        self.predictor = predictor.eval()
        self.threshold = threshold

    def decide(self, pov, s):
        self._pov = pov
        try:
            return super().decide(pov,s)
        finally:
            self._pov = None

    @torch.inference_mode()
    def choose_pursuit(self, s, box):
        # Hunter invokes this only after the detection, engagement and timeout checks.
        features = torch.from_numpy(chase_features(self._pov,s,box))
        logits = self.predictor(features)
        confidence, index = logits.softmax(-1).max(-1)
        if not np.isfinite(confidence.item()) or confidence.item() < self.threshold:
            return super().choose_pursuit(s,box)
        action = ACTIONS[index.item()]
        if action == 'attack':
            # Keep the close-range, aim and strike-count requirements.
            return super().choose_pursuit(s,box)
        if action in ('forward','forward_jump'):
            self.chase_pos = s['x'], s['z']
            self.strikes = 0
        if ((action=='look_down' and s['pitch']>=75) or
                (action=='look_up' and s['pitch']<=-60)):
            return super().choose_pursuit(s,box)
        self.phase = 'local_chase'
        return action
