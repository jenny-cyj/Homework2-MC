import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import torch

from mc_rl.trunk import trunk_net
from mc_rl.woodland_v3 import WoodlandV3


NEAR = (.5, .5, .4, .7, .93, True)
FAR = (.5, .5, .08, .2, .94, True)


class WoodNavigationTests(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'trunk.pt'
            torch.save(trunk_net().state_dict(), path)
            self.agent = WoodlandV3(path, 'wood')
        self.obs = {'pov': np.zeros((512, 512, 3), dtype=np.uint8)}
        self.state = dict(x=0, y=64, z=0, dist=0, home_rel=180, air=300,
                          yaw=0, pitch=0, stuck=0, ticks=0, log=0, life=20)

    def step(self, target=None, **changes):
        self.state.update(changes)
        self.agent.detect = Mock(return_value=target)
        return self.agent.choose(self.obs, self.state)

    def test_scan_then_move_then_interrupt_when_target_appears(self):
        for _ in range(5):
            self.assertEqual(self.step(), 'turn_right_big')
        self.assertEqual(self.step(), 'forward_jump')
        self.assertEqual(self.agent.phase, 'explore')
        self.assertEqual(self.step(NEAR), 'chop')

    def test_aiming_does_not_count_as_collision(self):
        self.assertEqual(self.step((.15, .5, .08, .1, .92, False)), 'turn_left')
        self.assertEqual(self.step(FAR, stuck=8), 'forward_jump')
        self.assertEqual(self.step(FAR, z=1.5), 'forward_jump')
        self.assertEqual(self.step(NEAR, z=3), 'chop')

    def test_blocked_target_relocates_and_rechecks(self):
        target = (.56, .5, .14, .3, .9, False)
        self.assertEqual(self.step(target), 'forward')
        self.assertEqual(self.step(target), 'forward_jump')
        self.assertIn(self.step(target), ('turn_left_big', 'turn_right_big'))
        self.assertEqual(self.agent.phase, 'recover')
        for n in range(3):
            self.assertEqual(self.step(target, z=n), 'forward_jump')
            self.agent.detect.assert_not_called()
        self.assertEqual(self.step(NEAR), 'chop')

    def test_extreme_pitch_cannot_repeat_look_up(self):
        self.assertEqual(self.step((.5, .15, .4, .5, .9, False), pitch=-90), 'chop')
        self.assertEqual(self.step(), 'look_level')

    def test_no_log_recovery_and_inventory_reset(self):
        self.step(NEAR)
        self.agent.swings_without_log = 7
        self.step(NEAR)
        self.assertEqual(self.agent.phase, 'recover')
        self.assertEqual(self.step(NEAR, log=1), 'chop')
        self.assertEqual(self.agent.swings_without_log, 1)
        self.assertEqual(self.agent.relocating, 0)
        self.agent.reset()
        self.assertFalse(self.agent.blocks)
        self.assertEqual(self.agent.swings_without_log, 0)

    def test_high_ledge_blocks_approach(self):
        self.obs['pov'] = np.random.default_rng(3).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.assertIn(self.step(FAR, y=90), ('turn_left_big', 'turn_right_big'))
        self.assertEqual(self.agent.phase, 'recover')

    def test_tasks_share_navigation_but_keep_crafting_and_emergency_priority(self):
        for task in ('craft', 'tools', 'survive_day'):
            self.agent.task = task
            self.agent.reset()
            self.assertEqual(self.step(FAR, log=0), 'forward_jump')
            self.assertEqual(self.step(NEAR, log=3), 'craft_planks')
            self.agent.detect.assert_not_called()
        self.agent.shelter = Mock(return_value='dig_down')
        self.assertEqual(self.step(FAR, life=8), 'dig_down')
        self.assertEqual(self.step(FAR, air=200), 'forward_jump')
        self.assertEqual(self.agent.phase, 'swim')
