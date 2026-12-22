"""Input-frame and action-order tests for the optional look-down policy."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mc_rl.day_lookdown import LookDownDay, ShoreDay
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.macros import MACRO_INDEX, action_mask, expand
from mc_rl.mock_env import MockSurviveEnv
from scripts.lookdown_report import inspect, rebound, scans


class LookDownTests(unittest.TestCase):
    def setUp(self):
        base = MockSurviveEnv(privileged=False)
        self.addCleanup(base.close)
        raw = base.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(raw))
        self.state = dict(snapshot(raw, mem), y=71, pitch=0, ticks=100)
        self.image = np.zeros((512, 512, 3), dtype=np.uint8)
        self.prey = Mock()
        self.prey.candidates.return_value = []
        self.trunk = Mock()
        self.trunk.candidates.return_value = []
        self.agent = LookDownDay(self.trunk, self.prey)
        self.agent.hunting = True
        self.agent.scan_left = 0

    def step(self, pitch=0, **kw):
        state = dict(self.state, pitch=pitch, **kw)
        action = self.agent.choose({'pov': self.image}, state)
        self.assertTrue(action_mask(state)[MACRO_INDEX[action]])
        self.state['ticks'] = state['ticks'] + 8
        return action

    def scan(self):
        for pitch in (0, 15, 30):
            self.assertEqual(self.step(pitch), 'look_down')
        self.assertEqual(self.step(45), 'look_level')

    def test_camera_only_then_fresh_horizon_and_cooldown(self):
        for pitch, delta in ((0, 15), (15, 15), (30, 15), (45, -45)):
            action = self.step(pitch)
            move, = expand(action, dict(self.state, pitch=pitch), 8)
            self.assertEqual(set(move), {'camera'})
            np.testing.assert_allclose(move['camera'] * 8, [delta, 0])
        self.assertEqual(self.agent.verdict, 'clear')
        self.assertEqual(self.prey.candidates.call_count, 1)
        self.assertEqual(self.step(), 'forward_jump')
        self.assertEqual(self.prey.candidates.call_count, 2)
        self.assertEqual(self.step(x=self.state['x']+1), 'forward_jump')
        self.assertEqual(self.step(ticks=196, x=self.state['x']+2), 'look_down')

    def test_rechecks_shore_after_lifting_head(self):
        self.scan()
        self.image[:, :, 2] = 220
        self.assertEqual(self.step(), 'turn_right_big')
        self.assertEqual(self.agent.phase, 'bank')

    def water(self, side):
        self.image.fill(0)
        half = slice(0, 256) if side == 'left' else slice(256, 512)
        self.image[256:, half, 2] = 200

    def test_both_policies_turn_away_and_suppress_immediate_reverse(self):
        for cls in (LookDownDay, ShoreDay):
            for side, action, yaw in (('right', 'turn_left_big', -60),
                                      ('left', 'turn_right_big', 60)):
                with self.subTest(cls=cls, side=side):
                    self.agent = cls(self.trunk, self.prey)
                    self.agent.hunting = True
                    self.agent.scan_left = 0
                    self.water(side)
                    self.assertEqual(self.step(y=65, dist=8, home_rel=180), action)
                    self.image.fill(0)
                    self.assertEqual(self.step(y=65, dist=8, yaw=yaw, home_rel=yaw),
                                     'forward_jump')
                    self.assertFalse(self.agent.shore_log)
                    self.assertEqual(self.agent.water_turns, 0)

    def test_turn_commitment_expires_by_distance_or_time(self):
        for release in (dict(x=self.state['x']+2), dict(ticks=180)):
            self.agent.reset()
            self.agent.hunting = True
            self.agent.scan_left = 0
            self.water('right')
            self.assertEqual(self.step(ticks=100), 'turn_left_big')
            self.water('left')
            self.assertEqual(self.step(yaw=-60), 'turn_left_big')
            self.assertTrue(self.agent.shore_log['held'])
            self.assertEqual(self.step(yaw=-120, **release), 'turn_right_big')
            self.assertFalse(self.agent.shore_log['held'])
            self.agent.reset()
            self.assertIsNone(self.agent.shore)

    def test_downward_water_uses_the_wet_view_and_avoids_steer(self):
        self.assertEqual(self.step(), 'look_down')
        self.water('right')
        self.step(15)
        self.image.fill(0)
        self.step(30)
        self.step(45)
        self.assertEqual(self.step(), 'turn_left_big')
        self.assertEqual(self.agent.shore_log['source'], 'down')
        self.assertEqual(self.step(y=65, dist=8, yaw=-60, home_rel=-60), 'forward_jump')

    def test_bent_down_pickup_cannot_walk_into_water(self):
        for cls in (LookDownDay, ShoreDay):
            self.agent = cls(self.trunk, self.prey)
            self.agent.hunting = True
            self.agent.bearing = 0
            self.agent.pickup = 2
            self.image.fill(0)
            self.assertEqual(self.step(30), 'forward')
            self.water('right')
            self.assertEqual(self.step(30), 'turn_left_big')
            self.assertEqual(self.agent.shore_log['source'], 'pursuit')
            self.assertIsNone(self.agent.bearing)
            self.assertEqual(self.step(30, yaw=-60), 'look_level')

    def test_side_water_does_not_interrupt_downward_pickup(self):
        self.agent.bearing = 0
        self.agent.pickup = 1
        self.image[256:, 338:, 2] = 200
        self.assertEqual(self.step(30), 'forward')
        self.assertFalse(self.agent.shore_log)

    def test_air_and_injury_override_water_turns(self):
        for change, stage in ((dict(air=260), 'surface'), (dict(damage_recent=3), 'site')):
            self.agent.reset()
            self.agent.hunting = True
            self.agent.scan_left = 0
            self.water('right')
            self.assertEqual(self.step(), 'turn_left_big')
            self.step(**change)
            self.assertEqual(self.agent.stage, stage)
            self.assertIsNone(self.agent.shore)
            self.assertFalse(self.agent.shore_log)

    def test_six_level_water_vetoes_still_stop_the_hunt(self):
        self.water('right')
        for i in range(6):
            self.assertEqual(self.step(yaw=-60*i), 'turn_left_big')
        self.assertTrue(self.agent.retired)
        self.step()
        self.assertEqual(self.agent.stage, 'site')

    def test_dry_bank_veto_is_not_treated_as_water(self):
        self.prey.candidates.return_value = [[.5, .5, .09, .09, .9]]
        with patch('mc_rl.day_controller.exposed_drop', return_value=True):
            self.assertEqual(self.step(y=78), 'turn_right_big')
        self.assertEqual(self.agent.phase, 'bank')
        self.assertFalse(self.agent.shore_log)
        self.assertIsNone(self.agent.shore)

    def test_rebound_metric_works_for_both_directions(self):
        for a, b in (('left', 'right'), ('right', 'left')):
            first = dict(phase='bank', yaw=359, action=f'turn_{a}_big')
            undo = dict(phase='steer', action=f'turn_{b}_big')
            self.assertTrue(rebound(first, undo, dict(first, yaw=1)))
            self.assertFalse(rebound(first, undo, dict(first, yaw=10)))
            self.assertFalse(rebound(first, first, first))

    def test_water_and_lava_seen_only_when_looking_down(self):
        for color, reason in (((0, 0, 210), 'water'), ((220, 100, 0), 'lava')):
            with self.subTest(reason=reason):
                self.agent.reset()
                self.agent.hunting = True
                self.agent.scan_left = 0
                self.image.fill(0)
                self.assertEqual(self.step(), 'look_down')
                self.image[:] = color
                self.assertEqual(self.step(15), 'look_down')
                self.image.fill(0)
                self.assertEqual(self.step(30), 'look_down')
                self.assertEqual(self.step(45), 'look_level')
                self.assertIn(self.step(), ('turn_left_big', 'turn_right_big'))
                self.assertEqual(self.agent.probe_log['reason'], reason)

    def test_persistent_detail_needed(self):
        self.step()
        self.image[::2] = 255
        self.step(15)
        self.image.fill(0)
        self.step(30)
        self.step(45)
        self.assertEqual(self.agent.verdict, 'clear')
        self.step()
        self.step(ticks=210)
        self.image[::2] = 255
        self.step(15)
        self.step(30)
        self.step(45)
        self.assertEqual(self.agent.verdict, 'drop')
        self.assertIn(self.step(), ('turn_left_big', 'turn_right_big'))

    def test_priority_transitions(self):
        for change, stage in ((dict(air=230), 'surface'), (dict(damage_recent=3), 'site'),
                              (dict(life=9), 'site'), (dict(ticks=8000), 'site'),
                              (dict(food=17, meat=1, beef=1), 'eat')):
            with self.subTest(change=change):
                self.agent.reset()
                self.agent.hunting = True
                self.agent.scan_left = 0
                self.assertEqual(self.step(ticks=100), 'look_down')
                self.step(15, **change)
                self.assertEqual(self.agent.stage, stage)
                self.assertIsNone(self.agent.origin)
                self.assertEqual(self.agent.probe_log['event'], 'abort')

    def test_fall_and_camera_failure_restore_then_turn(self):
        for pitch, y in ((0, 71), (15, 68)):
            self.agent.reset()
            self.agent.hunting = True
            self.agent.scan_left = 0
            self.assertEqual(self.step(), 'look_down')
            self.assertEqual(self.step(pitch, y=y), 'look_level')
            self.assertIn(self.step(), ('turn_left_big', 'turn_right_big'))
            self.assertIsNone(self.agent.origin)

    def test_guard_veto_low_ground_and_reset(self):
        self.assertEqual(self.step(y=64), 'forward_jump')
        self.image[::2] = 255
        self.image[:, ::2] = 130
        self.assertIn(self.step(y=78), ('turn_left_big', 'turn_right_big'))
        self.assertFalse(self.agent.probe_log)
        self.image.fill(0)
        self.assertEqual(self.step(), 'look_down')
        self.agent.reset()
        self.assertIsNone(self.agent.origin)
        self.assertIsNone(self.agent.last_probe)
        self.step()
        self.assertEqual(self.agent.stage, 'wood')
        self.assertFalse(self.agent.probe_log)

    def test_damage_guard_and_dark_descent_keep_priority(self):
        self.step()
        self.step(15, damage_recent=3)
        self.assertEqual(self.agent.risk_reason, 'damage')
        self.agent.reset()
        self.agent.hunting = True
        self.agent.scan_left = 0
        self.step()
        for i in range(5):
            self.step(15 if i == 0 else 0, y=62, sky=0, light=3)
            self.assertEqual(self.agent.dark_steps, i+1)
        self.assertEqual(self.agent.risk_reason, 'dark_descent')

    def test_failed_restore_cannot_release_forward(self):
        self.scan()
        self.assertIn(self.step(45), ('turn_left_big', 'turn_right_big'))
        self.assertEqual(self.agent.probe_log['reason'], 'unstable')

    def test_jump_from_69_cannot_trigger_high_ground_by_itself(self):
        for i, y in enumerate((69, 70.024, 70.166, 69)):
            self.assertEqual(self.step(y=y, x=self.state['x']+i), 'forward_jump')
            self.assertFalse(self.agent.probe_log)

    def test_jump_still_checks_visual_warning_but_counts_drop_from_ground(self):
        self.step(y=69)
        self.image[::2] = 255
        self.assertEqual(self.step(y=70.024), 'look_down')
        self.assertEqual(self.agent.probe_log['reason'], 'texture')
        self.image.fill(0)
        self.assertEqual(self.step(15, y=68), 'look_down')
        self.assertEqual(self.step(30, y=68), 'look_down')
        self.assertEqual(self.step(45, y=68), 'look_level')
        self.assertEqual(self.agent.verdict, 'clear')

    def test_report_counts_camera_time_without_next_stride(self):
        rows = []
        for i, pitch in enumerate((0, 15, 30, 45, 0, 0)):
            action = self.step(pitch)
            rows.append(dict(self.state, pitch=pitch, action=action, stage='hunt',
                             ticks=i*8, end=i*8+8, end_hp=20, probe=self.agent.probe_log,
                             end_x=self.state['x']+max(0, i-3), end_z=self.state['z']))
        full, = scans(rows)
        item = inspect(rows, *full)
        self.assertEqual(item['complete'], 1)
        self.assertEqual(item['camera_ticks'], 32)
        self.assertEqual(item['away_ticks'], 16)
        partial, = scans(rows[:4])
        cut = inspect(rows[:4], *partial)
        self.assertEqual(cut['outcome'], 'truncated')
        self.assertEqual(cut['complete'], 0)
        self.assertEqual(cut['away_ticks'], '')
