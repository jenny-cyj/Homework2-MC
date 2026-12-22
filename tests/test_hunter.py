import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.hunter import Hunter, choose_prey
from mc_rl.mock_env import MockSurviveEnv


class HunterTests(unittest.TestCase):
    def setUp(self):
        self.prey = Mock()
        self.prey.candidates.return_value = []
        self.agent = Hunter(Mock(), self.prey)
        self.obs = {'pov': np.zeros((512,512,3), dtype=np.uint8)}
        self.state = dict(x=0, y=65, z=0, yaw=0, pitch=0, dist=0, home_rel=0, air=300,
                          hand='wooden_sword', wooden_sword=1, meat=0, ticks=800)

    def act(self, boxes=(), **state):
        self.prey.candidates.return_value = boxes
        return self.agent.choose(self.obs, dict(self.state, **state))

    def test_aim_before_attack_and_collect(self):
        self.assertEqual(self.act([(.8,.5,.25,.3,.8)]), 'turn_right')
        self.assertEqual(self.act([(.5,.7,.25,.3,.8)]), 'look_down')
        self.assertEqual(self.act([(.5,.5,.25,.3,.8)]), 'attack')
        self.assertEqual(self.act(), 'forward')
        self.assertEqual(self.agent.phase, 'collect')
        self.act(meat=1)
        self.assertEqual(self.agent.last_meat, 1)
        self.assertEqual(self.agent.pickup, 0)
        self.agent.reset()
        self.assertFalse(self.agent.hunting)
        self.assertEqual(self.agent.last_meat, 0)

    def test_target_size_confidence_and_tracking(self):
        self.assertIsNone(choose_prey([(.5,.5,.01,.02,.99)], 0, None))
        self.assertIsNone(choose_prey([(.5,.5,.4,.3,.2)], 0, None))
        self.assertEqual(self.act([(.5,.5,.07,.08,.8)]), 'forward_jump')
        self.assertEqual(self.act([(.5,.5,.27,.29,.22),(.9,.6,.28,.3,.7)]), 'attack')
        self.assertEqual(self.act(air=150), 'forward_jump')
        self.assertIsNone(self.agent.bearing)

    def test_abandon_stuck_chase(self):
        for _ in range(5):
            self.act([(.5,.5,.07,.08,.8)])
        self.assertEqual(self.agent.phase, 'disengage')

    def test_arm_from_three_logs(self):
        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                env = MockSurviveEnv(action_repeat=repeat, privileged=False)
                self.addCleanup(env.close)
                env.reset()
                env.inv['log'] = 3
                obs = env._obs()
                for _ in range(88 // repeat):
                    obs, _, _, _ = env.step(self.agent(obs, env))
                self.assertEqual(env.hand, 'wooden_sword')
                self.assertIsNotNone(env.table)
                self.assertEqual(env.inv['wooden_pickaxe'], 0)
                self.assertEqual(self.agent.macros[-1], 'equip_sword')
                self.prey.candidates.assert_not_called()

    def test_fallback_if_no_trees(self):
        self.act(wooden_sword=0, hand='air', ticks=2000, log=0)
        self.assertTrue(self.agent.hunting)
        self.assertEqual(self.agent.phase, 'survey')

class GuardTests(unittest.TestCase):
    def test_fur_filtered_before_target_selection(self):
        from mc_rl.prey_guard import GuardedPrey
        pov = np.full((64,64,3), [142,142,142], dtype=np.uint8)
        pov[:,:32,:] = [129,127,127]
        detector = Mock()
        sheep = (.75,.5,.4,.6,.6)
        detector.candidates.return_value = [(.25,.5,.4,.6,.9), sheep]
        guard = GuardedPrey(detector)
        self.assertEqual(guard.candidates(pov,.16), [sheep])
        self.assertEqual(guard.rejected, 1)
