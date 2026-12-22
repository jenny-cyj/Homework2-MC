"""Check the public agent interface and the independent occupancy calculation."""
import unittest
from unittest.mock import Mock

from mc_rl.mock_env import MockSurviveEnv
from mc_rl.woodland_v6 import WoodlandV6
from scripts.shelter_study import occupancy
from survive_day.eval import AgentEnvView


class ShelterTests(unittest.TestCase):
    def test_public_interface(self):
        for repeat in (1,8):
            with self.subTest(repeat=repeat):
                vision = Mock()
                agent = WoodlandV6(vision, 'shelter')
                env = MockSurviveEnv(action_repeat=repeat,privileged=False)
                self.addCleanup(env.close)
                view = AgentEnvView(env)
                obs = env.reset()
                for _ in range(560//repeat):
                    obs, _, done, _ = env.step(agent(obs,view))
                    self.assertFalse(done)
                self.assertTrue(env.sealed)
                self.assertGreaterEqual(env.depth,3)
                self.assertEqual(agent.mem.sealed,1)
                self.assertEqual(agent.phase,'inside')
                self.assertEqual(env.life,20)
                vision.candidates.assert_not_called()

    def test_interrupted_stay_is_not_continuous(self):
        start = dict(x=0,y=64,z=0,ticks=0,placements=0)
        dig = dict(start,y=61,ticks=48,macro='dig_down',sky=1,depth=3,sealed_ticks=0)
        seal = dict(dig,ticks=80,macro='seal_above',sky=0,placements=1,sealed_ticks=32)
        wait = dict(seal,macro='sneak',ticks=280,sealed_ticks=232)
        outside = dict(wait,ticks=288,x=2)
        back = dict(wait,ticks=296,sealed_ticks=240)
        later = dict(wait,ticks=456,sealed_ticks=400)
        ms, result = occupancy([start,dig,seal,wait,outside,back,later])
        self.assertEqual(ms['stay'],456)
        self.assertIsNone(result['first400'])
        self.assertEqual(result['longest'],200)
        self.assertTrue(result['inside_end'])
