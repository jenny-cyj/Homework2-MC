"""Movement must use the safety path. Tracking must not invent visible animals."""
import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.fast_aim import FastAim
from mc_rl.prey_track import TrackedAim
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView


class TrackingChecks(unittest.TestCase):
    def setUp(self):
        self.base = MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(self.base.close)
        self.view = AgentEnvView(self.base)
        self.obs = self.base.reset()
        self.obs['pov'] = np.full((512,512,3),(50,110,62),np.uint8)
        self.obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        self.obs['equipped_items']['mainhand']['type'] = 'wooden_sword'
        self.obs['location_stats'].update(pitch=0.,yaw=0.)
        self.detector = Mock()
        self.agent = TrackedAim(Mock(),self.detector)

    def step(self,*boxes):
        self.detector.candidates.return_value = list(boxes)
        action = self.agent(self.obs,self.view)
        for _ in range(len(self.agent.queue)):
            self.agent(self.obs,self.view)
        return action

    def test_motion_is_separate_from_aim(self):
        for move in (False,True):
            self.agent = FastAim(Mock(),self.detector,fine=True,moving=move)
            cmd = self.step([.58,.5,.14,.12,.85])
            self.assertEqual(bool(cmd['forward']),move)
            self.assertGreater(cmd['camera'][1],0)
            self.assertEqual(self.agent.mem.ticks,2)
            self.assertFalse(cmd['attack'])

    def test_close_or_lateral_target_keeps_turn_only(self):
        for x,size in ((.79,.10),(.58,.24)):
            self.agent = TrackedAim(Mock(),self.detector)
            cmd = self.step([x,.50,size,size,.90])
            self.assertFalse(cmd['forward'] or cmd['attack'])
            self.assertGreater(cmd['camera'][1],0)

    def test_safety_overrides_joint_movement_and_resets_lock(self):
        for hazard,rgb in [('lava',(245,94,10)),('water',(3,50,200))]:
            self.obs['pov'][310:440,:] = rgb
            self.agent = TrackedAim(Mock(),self.detector)
            cmd = self.step([.58,.5,.14,.12,.85])
            self.assertFalse(cmd['forward'] or cmd['attack'])
            self.assertIsNotNone(self.agent.proposed_move)
            self.assertEqual(self.agent.hazard,hazard)
            self.assertIsNone(self.agent.prey.last)
            self.assertEqual(self.agent.mem.ticks,8)

    def test_obstructed_diagonal_steps_share_same_timeout(self):
        for _ in range(16):
            self.assertTrue(self.step([.57,.5,.14,.12,.85])['forward'])
        self.assertFalse(self.step([.57,.5,.14,.12,.85])['forward'])
        self.assertEqual(self.agent.phase,'disengage')
        self.assertIsNone(self.agent.prey.last)

    def test_turn_wrap_and_weak_continuation(self):
        weak = [.5,.5,.15,.14,.21]
        self.assertFalse(self.step(weak)['attack'])
        self.assertIsNone(self.agent.target)
        self.obs['location_stats']['yaw'] = 179.
        self.step([.55,.5,.15,.14,.85])
        self.obs['location_stats']['yaw'] = -177.
        self.step(weak,[.25,.5,.25,.23,.95])
        self.assertAlmostEqual(self.agent.target[0],.5)
        self.assertEqual(self.agent.association['method'],'weak')
        self.assertTrue(self.agent.association['changed'])

    def test_temporal_lock_rejects_jump_and_expires(self):
        self.step([.5,.5,.14,.14,.85])
        self.assertFalse(self.step([.87,.5,.23,.23,.98])['attack'])
        self.assertIsNone(self.agent.target)
        self.assertEqual(self.agent.association['method'],'missing')
        self.step([.53,.5,.14,.14,.21])
        self.assertEqual(self.agent.association['method'],'weak')
        self.step()
        self.step()
        self.assertIsNone(self.agent.prey.last)
        self.step([.53,.5,.14,.14,.21])
        self.assertIsNone(self.agent.target)

    def test_moving_object_preferred_over_crossing_box(self):
        for x in (.4,.45,.5):
            self.step([x,.5,.12,.12,.84])
        self.step([.55,.5,.12,.12,.74],[.5,.5,.12,.12,.99])
        self.assertAlmostEqual(self.agent.target[0],.55)
        self.assertTrue(self.agent.association['changed'])

    def test_attack_lost_target_and_reset(self):
        box = [.5,.5,.23,.22,.85]
        self.assertTrue(self.step(box)['attack'])
        self.assertFalse(self.step()['attack'])
        self.assertEqual(self.agent.phase,'collect')
        self.agent.reset()
        self.assertIsNone(self.agent.prey.last)
        self.assertIsNone(self.agent.bearing)
