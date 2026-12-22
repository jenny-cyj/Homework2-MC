"""Deterministic checks for the eating controller, separate from actual game scores."""
import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.features import MEAT_ITEMS
from mc_rl.forager import Forager
from mc_rl.macros import MACRO_INDEX
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.task_env import TaskEnv
from mc_rl.tasks import TASK_INDEX


class ForagerTests(unittest.TestCase):
    def setUp(self):
        self.agent = Forager(Mock(), Mock())
        self.obs = {'pov': np.zeros((512, 512, 3), dtype=np.uint8)}
        self.state = dict(meat=1, mutton=1, hand='mutton', wooden_sword=1,
                          food=20, air=300, pitch=0, x=0, y=64, z=0, stuck=0)

    def act(self, **changes):
        return self.agent.choose(self.obs, dict(self.state, **changes))

    def test_task_and_switch_from_hunting(self):
        self.assertEqual(self.agent.task_index, TASK_INDEX['eat'])
        self.assertEqual(self.act(hand='wooden_sword'), 'equip_meat')
        self.assertEqual(self.act(hand='chicken', chicken=0), 'equip_meat')
        self.assertEqual(self.act(), 'sprint_jump')
        self.assertEqual(self.act(food=19), 'eat')
        self.agent.prey.candidates.assert_not_called()

    def test_resurface_before_eating_and_avoid_running_into_water(self):
        self.assertEqual(self.act(food=18, air=200), 'forward_jump')
        self.assertEqual(self.act(food=18), 'eat')
        self.obs['pov'][:,:,2] = 210
        self.assertEqual(self.act(), 'turn_right_big')
        self.assertIn('forward_jump', [self.act() for _ in range(7)])

    def test_stuck_and_failed_use(self):
        self.assertEqual(self.act(), 'sprint_jump')
        self.assertEqual(self.act(), 'turn_right_big')
        self.assertEqual(self.act(food=19), 'eat')
        self.assertEqual(self.act(food=19), 'look_up')
        self.assertEqual(self.act(food=19), 'eat')
        self.agent.reset()
        self.assertEqual(self.agent.failed_meals, 0)
        self.assertEqual(self.act(food=19), 'eat')

    def test_native_agent_repeats(self):
        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                env = MockSurviveEnv(action_repeat=repeat, privileged=False)
                self.addCleanup(env.close)
                env.reset()
                env.food = 19
                env.inv['wooden_sword'] = env.inv['chicken'] = 1
                env.hand = 'wooden_sword'
                obs = env._obs()
                for _ in range(56 // repeat):
                    obs, _, _, _ = env.step(self.agent(obs, env))
                self.assertEqual(self.agent.macros, ['equip_meat', 'eat'])
                self.assertEqual(env.inv['chicken'], 0)
                self.assertEqual(env.food, 20)

    def test_task_score_from_pickup_through_consumption(self):
        for item in MEAT_ITEMS:
            with self.subTest(item=item):
                env = TaskEnv(lambda seed: MockSurviveEnv(seed, privileged=False),
                              action_repeat=8, record=True, pov_size=64)
                self.addCleanup(env.close)
                env.reset('eat', 7)
                self.agent.reset()
                env.base.items.append([env.base.x, env.base.z, item])
                env.base.food = 19
                obs, _, done, _ = env.step(MACRO_INDEX['noop'])
                self.assertFalse(done)
                for expected in ('equip_meat', 'eat'):
                    macro = self.agent.choose(obs, env.state)
                    self.assertEqual(macro, expected)
                    self.assertTrue(obs['mask'][MACRO_INDEX[macro]])
                    obs, _, done, result = env.step(MACRO_INDEX[macro])
                self.assertTrue(done)
                self.assertEqual(result['episode']['score'], 100)
                self.assertEqual(result['episode']['milestones'],
                                 dict(meat1=8, hold=24, ate=64, fed=64))
                self.assertEqual(env.state['meat'], 0)
                self.assertEqual(env.state['food'], 20)
