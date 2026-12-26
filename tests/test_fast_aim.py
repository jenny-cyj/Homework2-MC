"""Repeat-one checks with synthetic public observations, no game or weights required."""
import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.fast_aim import FastAim, TURN_RATE
from mc_rl.local_chase import PursuitDay
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView


class AimTests(unittest.TestCase):
    def setUp(self):
        base = MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(base.close)
        self.view = AgentEnvView(base)
        self.obs = base.reset()
        self.obs['pov'] = np.full((512,512,3),(50,110,62),np.uint8)
        self.obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        self.obs['equipped_items']['mainhand']['type'] = 'wooden_sword'
        self.obs['location_stats'].update(pitch=0.,yaw=0.)
        self.prey = Mock()
        self.box(.5,.5)

    def box(self,u,v,size=.25):
        self.prey.candidates.return_value = [[u,v,size,size,.95]]

    def play(self,agent,n):
        return [agent(self.obs,self.view) for _ in range(n)]

    def test_original_and_high_frequency(self):
        self.box(.8,.5)
        for agent,count in ((PursuitDay(Mock(),self.prey),1),
                            (FastAim(Mock(),self.prey),4),
                            (FastAim(Mock(),self.prey,True),4)):
            actions = self.play(agent,8)
            self.assertEqual(agent.mem.decisions,count)
            self.assertEqual(agent.mem.ticks,8)
            self.assertAlmostEqual(sum(a['camera'][1] for a in actions),15)
            self.assertEqual(agent.tracking,1)

    def test_steering_can_stop_mid_turn(self):
        self.box(.8,.5)
        agent = FastAim(Mock(),self.prey)
        self.play(agent,2)
        self.box(.5,.5)
        action = self.play(agent,1)[0]
        self.assertTrue(action['attack'])
        np.testing.assert_array_equal(action['camera'],[0,0])

    def test_edge_of_box_and_small_continuous_pitch(self):
        self.box(.58,.45,.22)
        coarse = FastAim(Mock(),self.prey)
        fine = FastAim(Mock(),self.prey,True)
        self.assertEqual(self.play(coarse,1)[0]['attack'],1)
        cmd = self.play(fine,1)[0]
        self.assertEqual(cmd['attack'],0)
        pitch,yaw = cmd['camera']
        self.assertTrue(-TURN_RATE < pitch < 0 < yaw <= TURN_RATE)

    def test_pig_swing_during_fine_correction(self):
        self.prey.small_prey = True
        self.box(.56,.55,.22)
        agent = FastAim(Mock(),self.prey,True)
        moves = self.play(agent,16)
        self.assertEqual([m['attack'] for m in moves],[1]*8+[0]*8)
        self.assertGreater(moves[0]['camera'][1],0)
        self.assertEqual(agent.strikes,1)

    def test_pig_edge_and_distance_still_gate_attack(self):
        self.prey.small_prey = True
        for u,size in ((.58,.22),(.51,.08)):
            self.box(u,.5,size)
            agent = FastAim(Mock(),self.prey,True)
            self.assertFalse(self.play(agent,1)[0]['attack'])

    def test_strike_waveform_and_reset(self):
        for fine in (False,True):
            agent = FastAim(Mock(),self.prey,fine)
            moves = self.play(agent,32)
            self.assertEqual([a['attack'] for a in moves],([1]*8+[0]*8)*2)
            self.assertEqual(agent.strikes,2)
            self.assertEqual(agent.mem.ticks,32)
            self.assertEqual(agent.pickup,3)
            self.assertEqual(agent.mem.stuck,3)
            self.assertEqual(self.play(agent,1)[0]['forward'],1)
            self.assertEqual(agent(self.obs,AgentEnvView(self.view))['attack'],1)
            self.assertEqual(agent.mem.ticks,2)

    def test_missing_box_and_surface_cancel_attack(self):
        agent = FastAim(Mock(),self.prey)
        self.play(agent,2)
        self.prey.candidates.return_value = []
        self.assertEqual(self.play(agent,1)[0]['attack'],0)
        self.assertEqual(agent.phase,'collect')
        self.assertEqual(agent.mem.ticks,10)
        self.box(.5,.5)
        agent = FastAim(Mock(),self.prey)
        self.play(agent,2)
        self.obs['life_stats']['air'] = 200
        self.assertEqual(self.play(agent,1)[0]['attack'],0)
        self.assertEqual(agent.stage,'surface')

    def test_no_artificial_blocking_or_early_timeout(self):
        self.box(.5,.5,.14)
        agent = FastAim(Mock(),self.prey)
        self.play(agent,32)
        self.assertEqual(agent.blocked,3)
        self.play(agent,1)
        self.assertEqual(agent.phase,'disengage')
        self.box(.85,.5)
        agent = FastAim(Mock(),self.prey)
        self.play(agent,240)
        self.assertEqual(agent.tracking,30)
        self.play(agent,1)
        self.assertEqual(agent.phase,'disengage')

    def test_lava_still_vetoes_approach(self):
        self.box(.5,.5,.14)
        self.obs['pov'][300:350,:,:] = (245,94,10)
        agent = FastAim(Mock(),self.prey,True)
        cmd = self.play(agent,1)[0]
        self.assertEqual(agent.hazard,'lava')
        self.assertEqual(cmd['forward'],0)
        self.assertEqual(agent.mem.ticks,8)
        self.assertIsNone(agent.motion_start)

    def test_reject_incompatible_env(self):
        self.view.action_repeat = 8
        with self.assertRaises(ValueError):
            self.play(FastAim(Mock(),self.prey),1)
