"""Recipe regression checks. These do not contribute to MineRL task scores."""
import unittest
from unittest.mock import Mock

from mc_rl.mock_env import MockSurviveEnv
from mc_rl.woodland_v6 import WoodlandV6


class V6RecipeTests(unittest.TestCase):
    def test_two_blocked_placements_do_not_unlock_tools(self):
        policy = WoodlandV6(Mock(), 'tools')
        env = MockSurviveEnv(action_repeat=1, privileged=False)
        self.addCleanup(env.close)
        env.reset()
        env.inv['log'] = 3
        obs = env._obs()
        attempts = 0
        for _ in range(200):
            action = policy(obs, env)
            if action['place'] == 'crafting_table':
                attempts += 1
                if attempts <= 2:
                    action['place'] = 'none'
            if env.table is None:
                self.assertEqual(action['nearbyCraft'], 'none')
            obs, _, done, _ = env.step(action)
            self.assertFalse(done)
            if env.hand == 'wooden_sword':
                break
        self.assertEqual(attempts, 3)
        self.assertEqual(policy.macros.count('craft_table'), 1)
        self.assertEqual(env.hand, 'wooden_sword')
        self.assertEqual(env.inv['wooden_pickaxe'], 1)

    def test_three_log_recipe_across_action_repeats(self):
        vision = Mock()
        policy = WoodlandV6(vision, 'tools')
        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                env = MockSurviveEnv(action_repeat=repeat, privileged=False)
                env.reset()
                env.inv['log'] = 3
                obs = env._obs()
                for _ in range(104 // repeat):
                    obs, _, done, _ = env.step(policy(obs, env))
                    self.assertFalse(done)
                self.assertEqual(policy.macros, ['craft_planks'] * 3 + [
                    'craft_stick', 'craft_table', 'place_table',
                    'craft_sword', 'craft_pickaxe', 'equip_sword'])
                self.assertIsNotNone(env.table)
                self.assertEqual(env.hand, 'wooden_sword')
                self.assertEqual(env.inv['wooden_pickaxe'], 1)
                self.assertEqual(env.inv['wooden_sword'], 1)
                self.assertEqual(env.inv['log'], 0)
                self.assertEqual(env.inv['planks'], 1)
                self.assertEqual(env.inv['stick'], 1)
                vision.candidates.assert_not_called()
                env.close()
