"""Optional specialist for an occluded shore, and memory of an overhead obstacle."""

import math

import torch

from mc_rl.water_escape import Escape, wrap
from mc_rl.water_policy import ANGLES


class Recovery(Escape):
    def __init__(self, water_actor, blind_actor):
        super().__init__(water_actor)
        self.water_actor = self.actor
        self.blind_actor = torch.jit.load(str(blind_actor), map_location="cpu").eval()

    def reset(self):
        super().reset()
        self.overhang = None
        self.last_heading = None
        self.first_choice = True

    def choose(self):
        if self.first_choice and self.bypass:
            x, _, z = self.history[0]
            a, _, b = self.history[-1]
            if math.hypot(a - x, b - z) > 2:
                self.overhang = (x, z)
        self.first_choice = False
        x, _, z = self.history[-1]
        observed = self.clear.copy()
        if self.overhang is not None:
            a, b = self.overhang
            angle = math.degrees(math.atan2(x - a, b - z))
            cone = abs(wrap(ANGLES - angle)) < 65
            # Only suppress a return toward the submerged obstruction when a
            # different open route is actually observed.
            if self.clear[~cone].max() > 0.65:
                self.clear[cone] = 0.0
        blind = self.clear.max() < 0.5
        self.actor = self.blind_actor if blind else self.water_actor
        if blind and self.goal is None and self.failed.max() < 0.35:
            self.goal = self.last_heading
        super().choose()
        self.trace.update(
            expert="blind" if blind else "water", avoid=self.overhang is not None
        )
        self.last_heading = self.goal
        self.clear[:] = observed
