import unittest
from unittest.mock import Mock

import numpy as np
import torch

from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.temporal_chase import ACTIONS, FEATURES, LENGTH, History, Policy, TemporalDay
from scripts.prepare_pursuit import windows
from scripts.train_pursuit import sequences


class SequenceTest(unittest.TestCase):
    def test_post_attack_is_strict_and_windows_are_unioned(self):
        ticks = np.array([0,16,200,208,304,312,496,512])
        actions = np.array(['forward']*len(ticks))
        actions[2:4] = 'attack'
        keep,after = windows(ticks, actions, dict(meat1=512))
        self.assertEqual(keep.tolist(),[True]*5+[False,True,False])
        self.assertEqual(np.flatnonzero(after).tolist(),[3,4])

    def test_history_never_reads_labels_or_bridges_missing_frames(self):
        x = np.ones((6,len(FEATURES)),np.float32)
        data = dict(visible=[True,True,False,True,True,True],x=x,eligible=[True]*6,
                    actions=['attack']*6,after=[False]*6,ticks=[8,16,24,32,64,72])
        saved = list(sequences(data))
        self.assertEqual([int(r[0][:,-1].sum()) for r in saved],[1,2,1,1,2])
        data['actions'] = ['forward']*6
        for a,b in zip(saved,sequences(data)):
            np.testing.assert_array_equal(a[0],b[0])
        self.assertEqual(History().append(8,x[0]).shape,(LENGTH,len(FEATURES)+1))

    def test_only_gru_uses_earlier_frames(self):
        torch.manual_seed(12)
        x = torch.ones(2,LENGTH,len(FEATURES)+1)
        x[0,:-1,:-1] = 2
        a,b = Policy('mlp')(x)
        torch.testing.assert_close(a,b)
        a,b = Policy('gru')(x)
        self.assertFalse(torch.allclose(a,b))
        x[:,:-1,-1] = 0
        a,b = Policy('gru')(x)
        torch.testing.assert_close(a,b)


class ControllerTest(unittest.TestCase):
    def setUp(self):
        env = MockSurviveEnv(privileged=False)
        self.addCleanup(env.close)
        obs = env.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(obs))
        self.s = snapshot(obs,mem)
        self.s.update(x=.5,z=.5,y=65,pitch=0,yaw=0,dist=10,home_rel=180)
        self.pov = np.full((512,512,3),(52,121,50),dtype=np.uint8)
        self.net = Mock()
        self.net.eval.return_value = self.net
        self.agent = TemporalDay(Mock(),Mock(),self.net)
        self.agent.hunting = True
        self.agent.prey.candidates.return_value = [[.32,.5,.13,.13,.9]]

    def act(self, action='forward_jump', **kwargs):
        scores = torch.zeros(1,len(ACTIONS))
        if action is not None:
            scores[0,ACTIONS.index(action)] = 12
        self.net.return_value = scores
        return self.agent.choose({'pov':self.pov},dict(self.s,**kwargs))

    def test_rules_own_strike_and_pickup(self):
        self.assertEqual(self.act('attack'),'turn_left')
        self.agent.prey.candidates.return_value = [[.5,.5,.24,.24,.92]]
        self.assertEqual(self.act(ticks=8),'attack')
        self.agent.prey.candidates.return_value = []
        self.assertEqual(self.act(ticks=16),'forward')
        self.assertEqual(self.agent.phase,'collect')
        self.assertIsNone(self.agent.history.last)
        self.assertEqual(self.agent.changed,0)

    def test_safety_checks_changes_and_resets(self):
        self.assertEqual(self.act(None),'turn_left')
        self.assertEqual(self.act(ticks=8),'forward_jump')
        self.assertEqual(self.agent.changed,1)
        self.pov[300:380] = (245,90,11)
        self.assertIn(self.act(ticks=16),('turn_right_big','turn_left_big'))
        self.assertEqual(self.agent.hazard,'lava')
        self.assertEqual(self.agent.changed,1)
        self.act(air=240,ticks=24)
        self.act(ticks=8000)
        self.assertEqual(self.agent.proposals,3)
        self.agent.reset()
        self.assertEqual(self.agent.proposals,0)
        self.assertIsNone(self.agent.history.last)
