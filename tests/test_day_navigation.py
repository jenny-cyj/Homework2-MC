"""Camera, landing and escape regressions using only public observations."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mc_rl.day_navigation import NavigationDay, Step, WaterState, landing_water, stuck_reason
from mc_rl.day_safety import GroundView
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv


def position(t, x=0, y=63, yaw=0, action='', phase='bank', pitch=0):
    return Step(t, x, y, 0, yaw, pitch, phase, action)


def picture(water=False):
    image = np.zeros((512, 512, 3), dtype=np.uint8)
    if water:
        image[260:, :, 2] = 210
    return image


class MemoryTests(unittest.TestCase):
    def test_survey_is_not_an_escape_loop(self):
        for phase in ('survey','track','route_scan'):
            seq = [position(t, action='turn_right_big', phase=phase) for t in range(0,80,8)]
            self.assertIsNone(stuck_reason(seq, position(80)))

    def test_direction_and_position_both_matter(self):
        seq = [position(t, action='turn_left_big') for t in range(0,32,8)]
        self.assertEqual(stuck_reason(seq, position(32)), 'spin')
        self.assertIsNone(stuck_reason(seq, position(32,x=1.1)))
        self.assertIsNone(stuck_reason(seq, position(104)))
        seq[2].phase = 'survey'
        self.assertIsNone(stuck_reason(seq, position(32)))

    def test_alternating_ledge_and_bank_can_cancel(self):
        seq = [position(8*i, yaw=345 if i%2 else -75, phase='ledge' if i%2 else 'bank',
                        action='turn_left_big' if i%2 else 'turn_right_big') for i in range(4)]
        self.assertEqual(stuck_reason(seq,position(32,yaw=285)), 'reversal')
        self.assertIsNone(stuck_reason(seq[:3],position(24,yaw=345)))

    def test_translation_stall_not_temporary_delay(self):
        seq = [position(t,action='forward_jump',phase='explore') for t in range(0,80,8)]
        self.assertIsNone(stuck_reason(seq[:-1],position(72)))
        self.assertEqual(stuck_reason(seq,position(80)),'blocked')
        seq[3].x = 3
        self.assertIsNone(stuck_reason(seq,position(80)))

    def test_sea_level_and_one_blue_frame_are_insufficient(self):
        state = WaterState()
        wet, dry = GroundView(picture(True)), GroundView(picture())
        self.assertEqual(state.update(position(0,y=62),dry,False,300,None),'land')
        self.assertEqual(state.update(position(8,y=62),wet,True,300,None),'bank')
        for t in (16,24,32):
            self.assertEqual(state.update(position(t,y=80),wet,True,300,None),'bank')

    def test_falling_into_shallow_water_and_reaching_land(self):
        state = WaterState()
        wet, dry = GroundView(picture(True)), GroundView(picture())
        for t,y,view,mode in [(0,73,dry,'land'),(8,73,wet,'bank'),(16,72,wet,'water'),
                              (24,72,dry,'water'),(32,73.2,dry,'water'),(40,73,dry,'land')]:
            self.assertEqual(state.update(position(t,y=y),view,view is wet,300,None),mode)

    def test_landing_strip_tracks_pitch_and_range(self):
        image = picture()
        image[290:330,215:297,2]=255
        view = GroundView(image)
        self.assertGreater(landing_water(view,30,2.1),.2)
        self.assertLess(landing_water(view,0,2.1),.01)
        self.assertLess(landing_water(view,30,1.2),.01)


class NavigationTests(unittest.TestCase):
    def setUp(self):
        env = MockSurviveEnv(privileged=False)
        self.addCleanup(env.close)
        raw = env.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(raw))
        self.state = dict(snapshot(raw,mem),ticks=0,y=63,x=0,z=0,yaw=0,pitch=0,dist=0)
        prey = Mock()
        prey.candidates.return_value = []
        self.agent = NavigationDay(Mock(),prey)
        self.agent.hunting = True
        self.agent.scan_left = 0

    def step(self, image=None, **kwargs):
        state = dict(self.state,**kwargs)
        action = self.agent.choose({'pov':picture() if image is None else image},state)
        self.assertTrue(action_mask(state)[MACRO_INDEX[action]])
        self.state['ticks'] += 8
        return action

    def test_check_before_jumping_and_veto_when_confirmed(self):
        image = picture()
        image[405:465,220:292,2]=210
        self.assertEqual(self.step(image),'look_down')
        self.assertEqual(self.agent.nav_log['event'],'inspect')
        self.assertIsNone(self.agent.chase_pos)
        self.assertEqual(self.step(pitch=15),'look_down')
        self.assertIn(self.step(picture(True),pitch=30),('turn_left_big','turn_right_big'))
        self.assertEqual(self.agent.shore_log['source'],'landing')

    def test_moving_target_is_replanned_after_clear_view(self):
        image = picture()
        image[400:465,220:292,2]=210
        self.assertEqual(self.step(image),'look_down')
        self.step(pitch=15)
        self.assertEqual(self.step(pitch=30),'look_level')
        with patch('mc_rl.hunter.Hunter.decide',return_value='turn_left'):
            self.assertEqual(self.step(),'turn_left')

    def test_side_water_does_not_block_a_clear_jump(self):
        image=picture()
        image[270:,:100,2]=220
        self.assertEqual(self.step(image),'forward_jump')

    def test_centered_small_pit_on_a_pitched_pickup(self):
        self.agent.bearing = 0
        self.agent.pickup = 2
        image = picture()
        image[275:340,219:293,2]=230
        self.assertEqual(self.step(image,pitch=30),'look_down')
        self.assertEqual(self.agent.nav_log['proposed'],'forward')
        self.assertEqual(self.step(pitch=45),'look_up')

    def test_inherited_height_probe_still_runs(self):
        self.assertEqual(self.step(y=72),'look_down')
        self.assertEqual(self.agent.probe_log['event'],'start')

    def test_emergency_wins_over_ongoing_recovery(self):
        self.step(picture(True),y=62)
        self.step(picture(True),y=62,yaw=60)
        self.assertIsNotNone(self.agent.rescue)
        self.assertEqual(self.step(air=240),'forward_jump')
        self.assertEqual(self.agent.phase,'surface')
        self.assertIsNone(self.agent.rescue)

    def test_damage_supersedes_pending_check(self):
        image = picture()
        image[400:465,220:292,2]=210
        self.step(image)
        self.step(damage_recent=4)
        self.assertEqual(self.agent.stage,'site')
        self.assertIsNone(self.agent.inspection)

    def test_reset_removes_all_navigation_memory(self):
        self.step(picture(True),y=62)
        self.step(picture(True),y=62,yaw=60)
        self.agent.reset()
        self.assertIsNone(self.agent.rescue)
        self.assertFalse(self.agent.trail)
        self.assertEqual(self.agent.water_state.mode,'land')

    def test_stuck_turns_switch_to_checked_dry_corridor(self):
        # One dry lane through side water, no automatic sixth water turn.
        for i in range(4):
            self.assertIn(self.step(picture(True),yaw=i*60),('turn_left_big','turn_right_big'))
        self.step(yaw=240)
        self.assertEqual(self.agent.nav_log['reason'],'spin')
        self.assertFalse(self.agent.retired)
        self.assertEqual(self.step(yaw=300),'forward')
        self.assertEqual(self.step(yaw=300,z=1.3),'forward')
        self.step(yaw=300,z=2.5)
        self.assertEqual(self.agent.nav_log['event'],'exit')
        self.assertEqual(self.agent.water_turns,0)

    def test_lava_interrupts_navigation(self):
        image = picture()
        image[405:430,228:292]=(235,98,0)
        self.assertIn(self.step(image),('turn_left_big','turn_right_big'))
        self.assertEqual(self.agent.nav_log['event'],'lava')

    def test_swimming_selects_the_landing_over_open_water(self):
        agent = self.agent
        open_water = picture(True)
        shore = picture()
        shore[421:,:,2] = 200
        self.step(open_water,y=62)
        for yaw in range(60,360,60):
            self.step(open_water,y=62,yaw=yaw)
        # First view with clear ground across the near water.
        self.assertEqual(self.step(shore,y=62,yaw=0),'forward_jump')
        self.assertEqual(agent.phase,'swim_out')
        self.assertEqual(agent.nav_log['mode'],'water')
        self.assertEqual(agent.nav_log['heading'],0)
        self.step(y=62.4,z=.6)
        self.assertIsNotNone(agent.rescue)
        self.step(y=63,z=1.5)
        self.assertIsNone(agent.rescue)
        self.assertEqual(agent.nav_log['event'],'exit')

    def test_replan_after_motion_does_not_reuse_old_views(self):
        self.agent._start(position(0),'blocked')
        self.agent.rescue.update(views=[position(0,yaw=60)], steps=1, heading=0)
        self.agent._retry(position(40,x=1.4))
        self.assertFalse(self.agent.rescue['views'])
        self.assertIsNone(self.agent.rescue['heading'])

    def test_no_safe_exit_is_bounded(self):
        lava = picture()
        lava[302:410,215:308]=(225,87,0)
        self.agent._start(position(0),'spin')
        for yaw in range(0,360,60):
            self.assertNotIn(self.step(lava,yaw=yaw),('forward','forward_jump'))
        self.assertIsNone(self.agent.rescue)
        self.assertEqual(self.agent.nav_log['event'],'no_route')

    def test_refuse_a_route_that_becomes_hot_during_alignment(self):
        agent = self.agent
        agent._start(position(0),'spin')
        agent.rescue.update(heading=0)
        lava = picture()
        lava[333:404,220:327]=(230,100,0)
        self.assertNotIn(self.step(lava),('forward','forward_jump'))
        self.assertEqual(agent.nav_log['event'],'retry')
        self.assertEqual(len(agent.failed),1)

    def test_jump_estimate_uses_observed_motion(self):
        prior = position(0,x=0,action='forward_jump')
        speed = self.agent.motion(position(8,x=1.9),prior)
        self.assertGreater(self.agent.jump_stride,1.5)
        self.assertAlmostEqual(speed,1.9)
        self.agent.check_landing(self.state,position(8),GroundView(picture()),speed,'forward_jump')
        self.assertGreater(self.agent.nav_log['distance'],2.2)

    def test_grass_ahead_does_not_end_a_swim_without_a_climb(self):
        state = WaterState()
        wet, dry = GroundView(picture(True)), GroundView(picture())
        previous = None
        for i, view in enumerate((wet,wet,dry,dry,dry)):
            p = position(i*8,y=62)
            state.update(p,view,view is wet,300,previous)
            previous = p
        self.assertEqual(state.mode,'water')
        self.assertEqual(state.update(position(40,y=63),wet,True,300,previous),'water')
        self.assertTrue(state.settling)
        self.assertEqual(state.update(position(48,y=63),wet,True,300,position(40,y=63)),'bank')

    def test_first_dry_step_near_water_pauses_before_another_swim_jump(self):
        wet = picture(True)
        self.step(wet,y=62)
        self.step(wet,y=62,yaw=60)
        self.assertEqual(self.step(wet,y=63,yaw=120),'noop')
        self.assertEqual(self.agent.nav_log['event'],'settle')
        self.step(wet,y=63,yaw=120)
        self.assertEqual(self.agent.nav_log['event'],'exit')

    def test_side_opening_requires_a_fresh_view(self):
        image = picture(True)
        image[260:,120:200] = 0
        self.agent._start(position(0),'spin')
        for yaw in range(0,360,60):
            action = self.step(image,yaw=yaw)
        self.assertEqual(action,'turn_left')
        self.assertNotIn(self.step(picture(True),yaw=285),('forward','forward_jump'))
        self.assertEqual(self.agent.nav_log['event'],'retry')

    def test_exhausted_local_search_does_not_retire_a_swimmer(self):
        for t in (0,100):
            p = position(t)
            p.swimming = True
            self.agent._release(p,False)
        self.assertFalse(self.agent.retired)
        for t in (200,300):
            self.agent._release(position(t),False)
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.agent.risk_reason,'no_dry_route')

    def test_clear_v1_probe_does_not_start_a_second_inspection(self):
        lower = picture()
        lower[407:440,230:281,2]=220
        self.assertEqual(self.step(lower,y=71),'look_down')
        for pitch in (15,30,45):
            self.step(pitch=pitch,y=71)
            self.assertEqual(self.agent.nav_log['event'],'shared')
        self.assertEqual(self.step(lower,y=71),'forward_jump')
        self.assertIsNone(self.agent.inspection)

    def test_v1_uses_a_projected_pool_visible_only_in_last_view(self):
        for pitch in (0,15,30):
            self.step(y=71,pitch=pitch)
        pool = picture()
        pool[220:257,218:294,2]=230
        self.assertEqual(self.step(pool,y=71,pitch=45),'look_level')
        self.assertEqual(self.agent.verdict,'water')
        self.assertIn(self.step(y=71),('turn_left_big','turn_right_big'))

    def test_far_water_alone_does_not_pause_at_horizon(self):
        far = picture()
        far[315:365,203:303,2]=220
        self.assertTrue(GroundView(far).water_path())
        self.assertEqual(self.step(far),'forward_jump')

    def test_blue_sky_during_a_steep_look_is_not_a_pool(self):
        coast = picture()
        coast[:200,:,2]=240
        self.assertEqual(landing_water(GroundView(coast),45,2.3),0)
        for pitch in (0,15,30,45):
            self.step(coast,pitch=pitch,y=71)
        self.assertEqual(self.agent.verdict,'clear')
        self.assertEqual(self.step(coast,y=71),'forward_jump')
