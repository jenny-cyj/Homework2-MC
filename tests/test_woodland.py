import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from mc_rl.woodland import Woodland, locate
from mc_rl.trunk import trunk_net
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView


class WoodlandTests(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.pt'
            torch.save(trunk_net().state_dict(), path)
            self.agent = Woodland(path)

    def test_localization(self):
        a = np.zeros((64,64), np.float32)
        a[0,0] = 1
        self.assertIsNone(locate(a))
        a[20:44,29:36] = .95
        self.assertTrue(locate(a)[-1])

    def test_actions(self):
        e = MockSurviveEnv(privileged=False)
        obs = e.reset()
        state = dict(air=300,ticks=0,life=20,log=0,pitch=0,stuck=0)
        self.agent.detect = lambda x: (.2,.5,.2,.45,.95,False)
        self.assertEqual(self.agent.choose(obs,state),'turn_left')
        self.agent.detect = lambda x: (.5,.5,.25,.45,.95,True)
        self.assertEqual(self.agent.choose(obs,state),'chop')
        state['log']=3
        self.assertEqual(self.agent.choose(obs,state),'craft_planks')
        state.update(sealed=1,sky=0,ticks=10000,y=60)
        self.assertEqual(self.agent.choose(obs,state),'sneak')

    def test_reset(self):
        env = MockSurviveEnv(privileged=False,action_repeat=1)
        self.agent.detect=lambda x:None
        for _ in range(2):
            view=AgentEnvView(env)
            act=self.agent(env.reset(),view)
            self.assertIn('camera',act)
            self.assertEqual(self.agent.mem.decisions,1)
            self.assertEqual(len(self.agent.queue),7)
            self.assertEqual(self.agent.scans,1)
