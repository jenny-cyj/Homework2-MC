import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.woodland_v5 import WoodlandV5, patches, wall


class HarvestChecks(unittest.TestCase):
    def setUp(self):
        self.vision = Mock()
        self.agent = WoodlandV5(self.vision, 'wood')
        self.state = dict(x=.5, z=.7, y=64, yaw=0, pitch=0, log=0, dist=0, ticks=0,
                          home_rel=0, air=300, life=20, stuck=0, dirt=0)
        self.pov = np.zeros((512,512,3), np.uint8)

    def step(self, *boxes, **changes):
        self.state.update(changes)
        self.vision.candidates.return_value = boxes
        return self.agent.choose({'pov':self.pov}, self.state)

    def test_reject_dirt_and_stone_at_contact(self):
        for color in [(111,79,54), (78,55,38), (84,84,84)]:
            self.agent.reset()
            self.pov[:] = color
            self.assertTrue(wall(self.pov))
            self.assertNotEqual(self.step((.5,.5,.9,.98,.94)), 'chop')
            self.assertIsNone(self.agent.column)

    def test_colour_reacquires_bark_after_detector_dropout(self):
        self.pov[:,100:412] = [60,47,29]
        self.pov[:,210:280] = [80,64,39]
        self.assertFalse(wall(self.pov))
        self.assertTrue(patches(self.pov))
        self.assertEqual(self.step(), 'look_down')
        self.assertEqual(self.step(pitch=15), 'chop')
        self.assertIsNotNone(self.agent.column)
        self.assertIn(self.step(dirt=1), ('turn_right_big','turn_left_big'))
        self.assertIsNone(self.agent.column)

    def test_two_trees_do_not_cause_loop(self):
        self.assertEqual(self.step((.69,.55,.08,.11,.64), z=.5), 'turn_right')
        self.assertEqual(self.step((.36,.58,.08,.17,.56), yaw=15), 'forward')

    def test_no_vision_when_swimming_or_crafting(self):
        self.agent.task = 'craft'
        self.assertEqual(self.step(log=3), 'craft_planks')
        self.assertEqual(self.step(air=200), 'forward_jump')
        self.vision.candidates.assert_not_called()

    def test_submission_rhythm_and_reset(self):
        from types import SimpleNamespace
        self.vision.candidates.return_value = []
        obs = dict(pov=self.pov)
        env = SimpleNamespace(action_repeat=1, action_space=SimpleNamespace(no_op=dict))
        yaw = sum(float(self.agent(obs, env)['camera'][1]) for _ in range(8))
        self.assertAlmostEqual(yaw, 60)
        self.assertEqual(self.agent.mem.decisions, 1)
        self.assertEqual(self.vision.candidates.call_count, 1)
        self.agent.finished.append((3.5, 1.5))
        self.agent(obs, SimpleNamespace(action_repeat=8, action_space=env.action_space))
        self.assertFalse(self.agent.finished)
        self.assertEqual(self.agent.mem.decisions, 1)
        self.assertEqual(self.agent.scans, 1)
