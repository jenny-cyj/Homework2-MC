"""Route 4. Offline entry point for survive_day.evaluate(agent)."""
from pathlib import Path

import torch

from mc_rl.day_guard import GuardedDayController
from mc_rl.day_vision import DayVision
from mc_rl.prey_guard import GuardedPrey

WEIGHTS = Path(__file__).resolve().parent / 'weights'


class SurvivalAgent(GuardedDayController):
    def __call__(self, observation, env):
        if self._env is None:
            # Avoid CPU oversubscription for two small, batch-size-one detectors.
            torch.set_num_threads(1)
        return super().__call__(observation, env)


agent = SurvivalAgent(DayVision(WEIGHTS/'trunk.torchscript'),
                      GuardedPrey(DayVision(WEIGHTS/'prey.torchscript')))
