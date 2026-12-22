import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mc_rl.mock_env import MockSurviveEnv
from mc_rl.task_env import TaskEnv
from mc_rl.trunk import trunk_net
from mc_rl.macros import MACRO_INDEX
from mc_rl.woodland_v2 import WoodlandV2
from survive_day.eval import AgentEnvView


class ExplorationTests(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.pt'
            torch.save(trunk_net().state_dict(), path)
            self.agent = WoodlandV2(path, 'explore')
        self.state = dict(air=300, x=0, y=64, pitch=0, z=6, dist=6, yaw=0, home_rel=-180)
        self.obs = {'pov': None}  # Exploration uses only standard location and air.

    def choose(self, **changes):
        self.state.update(changes)
        return self.agent.choose(self.obs, self.state)

    def test_jump_before_detour_and_no_turn_loop(self):
        self.assertEqual(self.choose(), 'forward_jump')
        self.assertEqual(self.choose(), 'forward_jump')
        self.assertIn(self.choose(), ('turn_left_big', 'turn_right_big'))
        self.assertEqual(len(self.agent.blocks), 1)
        self.assertEqual(self.choose(), 'forward_jump')

    def test_turn_away_from_home_and_avoid_blocked_heading(self):
        self.assertEqual(self.choose(home_rel=30), 'turn_left_big')
        self.agent.reset()
        self.agent.blocks.append((0, 6, 60))
        self.choose(home_rel=-180)
        self.choose()
        self.assertEqual(self.choose(), 'turn_left_big')

    def test_loop_breaks_even_if_moving_back_and_forth(self):
        self.choose()
        for i in range(20):
            turn = self.choose(z=6 + (i % 2), dist=6, home_rel=-180)
        self.assertIn(turn, ('turn_left_big', 'turn_right_big'))
        self.assertEqual(self.agent.phase, 'escape')
        self.assertEqual(self.choose(), turn)
        self.assertEqual(self.choose(home_rel=30), 'forward_jump')

    def test_high_ledge_guard(self):
        # Same open horizon, with a nearby flat surface or distant fine detail.
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        image[:300, :, 2] = 255
        self.obs["pov"] = image
        self.assertEqual(self.choose(y=90), 'forward_jump')
        image[310:] = np.random.default_rng(2).integers(0, 255, image[310:].shape)
        self.assertIn(self.choose(), ('turn_left_big', 'turn_right_big'))
        self.assertEqual(self.agent.phase, 'ledge')
        self.assertEqual(self.choose(air=240), 'forward_jump')

    def test_swim_then_steer(self):
        self.assertEqual(self.choose(air=200, home_rel=-25), 'forward_jump')
        self.assertEqual(self.agent.phase, 'swim')
        self.assertEqual(self.choose(air=300, z=7), 'turn_right_big')

    def test_new_environment_clears_memory_and_repeats_actions(self):
        for repeat in (1, 8):
            e = MockSurviveEnv(privileged=False, action_repeat=repeat)
            self.agent.blocks.append((0, 6, 60))
            action = self.agent(e.reset(), AgentEnvView(e))
            self.assertFalse(self.agent.blocks)
            self.assertEqual(action['jump'], 1)
            self.assertEqual(len(self.agent.queue), 8 // repeat - 1)

    def test_explore_milestones_with_task_tracker(self):
        env = TaskEnv(lambda seed: MockSurviveEnv(seed, privileged=False))
        self.addCleanup(env.close)
        obs = env.reset('explore')
        done = False
        while not done:
            macro = self.agent.choose(obs, env.state)
            obs, _, done, info = env.step(MACRO_INDEX[macro])
        self.assertEqual(info['episode']['score'], 100)
        self.assertIn('dist32', info['episode']['milestones'])

    def test_wood_still_uses_original_detector(self):
        self.agent.task = 'wood'
        self.agent.detect = lambda pov: (0.5, 0.5, 0.25, 0.4, 0.95, True)
        self.assertEqual(self.choose(log=0, pitch=0, stuck=0), 'chop')
