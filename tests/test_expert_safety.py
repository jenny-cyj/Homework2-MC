"""真实采集遇到的陡岸与水面脱困回归。"""

from types import SimpleNamespace
import unittest

import numpy as np

from mc_rl.expert import Expert
from mc_rl.privileged import GRID_CELLS, grid_index
from mc_rl.tasks import get_task


class ExpertSafetyTest(unittest.TestCase):
    def test_detects_cliff_before_one_forward_step_can_cross_edge(self):
        expert = Expert()
        expert.reset(get_task("explore"))
        grid = np.full(GRID_CELLS, 4)
        for y in (-3, -2, -1, 0):
            grid[grid_index(0, y, 3)] = 1
        state = {"yaw": 0, "x": 0.5, "z": 0.5}
        self.assertTrue(expert._hazard_ahead(state, {"grid": grid}))

    def test_stuck_swimmer_changes_direction_and_keeps_swimming_at_surface(self):
        expert = Expert()
        expert.reset(get_task("explore"))
        mem = SimpleNamespace(spawn=(0, 70, 10))
        state = {"x": 0, "y": 62, "z": 0, "yaw": 0, "pitch": 0,
                 "air": 250, "stuck": 8}
        # 出生点正前方是陡岸；应主动侧转脱困。
        self.assertEqual(expert.act(state, {}, mem, None), "turn_right_big")
        state.update(yaw=90, air=300)
        # 浮到水面后氧气恢复，仍应继续游，不能被 wander 的 chop 打断。
        self.assertEqual(expert.act(state, {}, mem, None), "forward_jump")
