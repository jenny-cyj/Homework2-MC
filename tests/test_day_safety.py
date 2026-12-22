"""Safety overrides and local pursuit inputs, without privileged observations."""
import unittest
from unittest.mock import Mock
import numpy as np
from mc_rl.day_safety import SafetyDay, GroundView
from mc_rl.chase_features import chase_features, FEATURES
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.macros import action_mask, MACRO_INDEX


class SafetyTests(unittest.TestCase):
    def setUp(self):
        env = MockSurviveEnv(privileged=False)
        self.addCleanup(env.close)
        obs = env.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(obs))
        self.state = snapshot(obs,mem)
        self.state.update(x=.5,z=.5,y=65,pitch=0,yaw=0,dist=10,home_rel=180)
        self.pov = np.full((512,512,3), (52,121,50),dtype=np.uint8)
        self.agent = SafetyDay(Mock(), Mock())
        self.agent.vision.candidates.return_value = []
        self.agent.prey.candidates.return_value = []
        self.agent.hunting = True
        self.agent.scan_left = 0

    def act(self, **kwargs):
        s = dict(self.state, **kwargs)
        move = self.agent.choose({'pov': self.pov},s)
        self.assertTrue(action_mask(s)[MACRO_INDEX[move]])
        return move

    def test_bank_does_not_cancel_its_own_turn(self):
        self.pov[300:,190:] = (28,62,210)
        self.assertEqual(self.act(),'turn_left_big')
        self.pov[:] = (60,125,47)
        self.assertEqual(self.act(yaw=-60, home_rel=55),'forward_jump')
        self.assertIsNone(self.agent.hazard)

    def test_no_path_stops_and_resets(self):
        self.pov[:] = (41,52,212)
        for i in range(6):
            self.assertEqual(self.act(yaw=60*i, ticks=i*8),'turn_right_big')
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.agent.risk_reason,'no_safe_path')
        self.agent.reset()
        self.assertEqual(self.agent.block_count,0)
        self.assertIsNone(self.agent.block_origin)
        self.assertIsNone(self.agent.turn)

    def test_lava_blocks_chase_even_with_nonlevel_pitch(self):
        self.agent.prey.candidates.return_value = [[.5,.5,.1,.1,.96]]
        self.pov[283:298,230:315] = (245,90,11)
        self.assertIn(self.act(pitch=15), ('turn_left_big','turn_right_big'))
        self.assertEqual(self.agent.hazard,'lava')
        self.assertIsNone(self.agent.bearing)
        self.assertNotEqual(self.agent.phase,'close_in')

    def test_no_veto_for_sky_and_sparse_colour(self):
        self.pov[:200] = (130,177,245)
        self.pov[304::30,209::25] = (234,81,10)
        self.assertIsNone(GroundView(self.pov).danger(self.pov,self.state))
        self.agent.prey.candidates.return_value = [[.5,.5,.3,.3,.95]]
        self.assertEqual(self.act(),'attack')

    def test_texture_at_height(self):
        self.pov[360::2] = (150,166,115)
        self.assertEqual(GroundView(self.pov).danger(self.pov,dict(self.state,y=69)),'ledge')
        self.assertIsNone(GroundView(self.pov).danger(self.pov,self.state))

    def test_side_water_and_dry_site(self):
        self.agent.retired = True
        self.pov[:,0:24] = (28,41,196)
        self.act(pitch=75)
        self.assertEqual(self.act(pitch=75),'turn_right_big')
        self.assertIsNone(self.agent.shaft)
        self.assertEqual(self.agent.hazard,'wet_site')
        self.pov[:] = (50,103,31)
        for i in range(6):
            self.assertEqual(self.act(x=i+1),'forward_jump')
        self.act(pitch=75)
        self.assertEqual(self.act(pitch=75),'dig_down')

    def test_no_unsafe_dig_after_retries(self):
        self.agent.retired = True
        self.agent.relocations = 5
        self.pov[:] = (210,80,32)
        self.act(pitch=75)
        self.assertEqual(self.act(pitch=75),'sneak')
        self.assertIsNone(self.agent.shaft)

    def test_surface_outranks_detour(self):
        self.pov[:] = (28,62,210)
        self.agent.shaft = 64
        self.agent.retired = True
        self.assertEqual(self.act(y=62,air=260),'forward_jump')
        self.assertEqual(self.agent.stage,'surface')
        self.assertIsNone(self.agent.shaft)
        self.assertEqual(self.agent.rescues,1)

    def test_inherited_damage_guard(self):
        self.act(damage_recent=4)
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.agent.risk_reason,'damage')

    def test_student_features_do_not_include_world_bearing(self):
        target = [.5,.5,.2,.3,.9,176]
        v = chase_features(self.pov,self.state,target)
        self.assertEqual(v.shape,(len(FEATURES),))
        np.testing.assert_allclose(v[:5],target[:5])
        self.assertLessEqual(abs(v).max(),1)

    def test_prediction_cannot_bypass_the_safety_layer(self):
        import torch
        from mc_rl.chase_features import ACTIONS
        from mc_rl.local_chase import LocalChaseDay
        net = Mock()
        net.eval.return_value = net
        net.return_value = torch.zeros(len(ACTIONS))
        net.return_value[ACTIONS.index('forward_jump')] = 12
        self.agent = LocalChaseDay(self.agent.vision,self.agent.prey,net)
        self.agent.hunting = True
        self.agent.prey.candidates.return_value = [[.32,.5,.13,.13,.9]]
        self.assertEqual(self.act(),'forward_jump')
        self.assertEqual(self.agent.phase,'local_chase')
        self.pov[280:350] = (225,99,10)
        self.assertIn(self.act(),('turn_right_big','turn_left_big'))
        self.assertEqual(self.agent.hazard,'lava')
        self.assertEqual(net.call_count,2)
        self.act(ticks=8000)
        self.assertEqual(net.call_count,2)

    def test_uncertain_predictions_fall_back_to_rules(self):
        import torch
        from mc_rl.chase_features import ACTIONS
        from mc_rl.local_chase import LocalChaseDay
        net = Mock()
        net.eval.return_value = net
        net.return_value = torch.zeros(len(ACTIONS))
        self.agent = LocalChaseDay(self.agent.vision,self.agent.prey,net)
        self.agent.hunting = True
        self.agent.prey.candidates.return_value = [[.32,.5,.13,.13,.9]]
        self.assertEqual(self.act(),'turn_left')
        self.assertEqual(self.agent.phase,'track')

    def test_other_side_on_return_after_a_scan(self):
        from mc_rl.bank_memory import MemoryDay
        self.agent = MemoryDay(self.agent.vision,self.agent.prey)
        self.agent.hunting = True
        self.agent.scan_left = 0
        self.pov[:] = (31,53,205)
        self.assertEqual(self.act(ticks=1000, yaw=300),'turn_right_big')
        self.assertEqual(self.act(ticks=1080, yaw=-60),'turn_left_big')
        self.assertEqual(self.agent.phase,'other_bank_direction')
        self.assertEqual(self.agent.scan_left,0)
        self.act(ticks=1160,yaw=300)
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.agent.risk_reason,'repeated_path')
        self.agent.reset()
        self.assertFalse(self.agent.rejected_paths)

    def test_bearing_expiry_and_distance(self):
        from mc_rl.bank_memory import same_approach
        prev = dict(x=3,y=4,z=3,yaw=359,ticks=200)
        self.assertTrue(same_approach(prev,dict(prev,ticks=241,yaw=1)))
        for changes in [dict(x=5),dict(y=6),dict(ticks=361),dict(yaw=45)]:
            self.assertFalse(same_approach(prev,{**prev,'ticks':241,**changes}))

    def test_loss_and_relock_without_progress(self):
        from mc_rl.local_chase import PursuitDay
        self.agent = PursuitDay(self.agent.vision,self.agent.prey)
        self.agent.hunting = True
        low_box = [[.41,.81,.21,.38,.61]]
        for tick in (1248,1272):
            self.agent.prey.candidates.return_value = low_box
            self.assertEqual(self.act(ticks=tick),'look_down')
            self.agent.prey.candidates.return_value = []
            self.assertEqual(self.act(ticks=tick+8,pitch=15),'forward_jump')
            self.assertEqual(self.act(ticks=tick+16,pitch=15),'look_level')
        self.agent.prey.candidates.return_value = low_box
        self.assertIn(self.act(ticks=1296),('turn_left_big','turn_right_big'))
        self.assertEqual(self.agent.phase,'stale_lock')
        self.agent.reset()
        self.assertEqual(self.agent.sightings,[])

    def test_shore_hold_expires_without_forcing_a_dig(self):
        from mc_rl.local_chase import PursuitDay
        self.agent = PursuitDay(self.agent.vision,self.agent.prey)
        self.agent.retired = True
        self.agent.relocations = 5
        self.agent.turn = 'turn_right_big'
        self.pov[:] = (40,60,203)
        self.act(pitch=75,ticks=3504)
        self.assertEqual(self.act(pitch=75,ticks=3512),'sneak')
        self.assertEqual(self.act(pitch=75,ticks=3584),'sneak')
        self.assertEqual(self.act(pitch=75,ticks=3592),'turn_left_big')
        self.assertIsNone(self.agent.shaft)
        self.assertEqual(self.agent.phase,'site_retry')
        self.assertEqual(self.act(pitch=75,ticks=3600),'look_level')
        self.agent.reset()
        self.assertIsNone(self.agent.retry_site_at)
        self.assertEqual(self.agent.site_retries,0)
