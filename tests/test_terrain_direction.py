"""Analytic depth fixtures, independent of the DA weights and Minecraft."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from mc_rl.day_navigation import Step
from mc_rl.terrain_direction import DirectionalSensor, encode_directions
from mc_rl.terrain_stride import DirectionGate
from mc_rl.unified import UnifiedPolicy


def plane(drop=0.):
    # A horizontal floor plus open sky, viewed through the virtual camera.
    q = (np.arange(512)+.5-256)*np.tan(np.radians(35))/256
    down = np.sin(np.radians(25))+q*np.cos(np.radians(25))
    depth = np.where(down > .02, (1.62+drop)/down, 80.)
    return np.broadcast_to(depth[:, None], (512, 512)).copy()


def pose(t=0, pitch=0, yaw=0, y=64, x=0):
    return Step(t, x, y, 0, yaw, pitch)


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((512, 512, 3), (85, 110, 80), np.uint8)
        self.maps = {224: plane(), 476: plane()}
        self.predict = Mock(side_effect=lambda im, input_side: self.maps[input_side])
        self.sensor = DirectionalSensor(self.predict)
        self.gate = DirectionGate(self.sensor)

    def observe(self, pitch=0):
        result = self.sensor.observe_directions(self.frame, yaw=179, pitch=pitch, tick=42)
        json.dumps(result, allow_nan=False)
        return result

    def check(self, p, action='forward_jump', side=None):
        return self.gate.check(self.frame, p, action, 'clear', None, side=side)

    def test_flat_and_shared_views(self):
        result = self.observe()
        self.assertEqual([d['relative_yaw_deg'] for d in result['directions']], [-30, 0, 30])
        for d in result['directions']:
            self.assertEqual(d['state'], 'pass')
            self.assertLess(d['drop_blocks'], .02)
            self.assertIsNone(d['headroom_blocks'])
            self.assertEqual(d['passability'], d['by_action']['forward'])
        self.assertEqual([c.kwargs['input_side'] for c in self.predict.call_args_list], [224, 476])
        x, mask = encode_directions(result)
        self.assertEqual(x.shape, (3, 12))
        self.assertTrue(mask[1, 2])
        self.assertFalse(mask[1, 3])
        self.assertEqual(x[1, 2], x[1, 3])

    def test_invalid_pixels_and_out_of_view(self):
        self.maps[476][:] = np.nan
        lane = self.observe()['directions'][1]
        self.assertEqual(lane['state'], 'unknown')
        self.assertIsNone(lane['conflict'])
        self.assertIsNone(lane['passability'])
        self.assertEqual(lane['depth_status']['476'], 'invalid')
        self.predict.reset_mock()
        for lane in self.observe(-90)['directions']:
            self.assertFalse(lane['valid'])
            self.assertIsNone(lane['drop_blocks'])
            self.assertIsNone(lane['water_risk'])
        self.predict.assert_not_called()

    def test_invalid_inputs_fail_before_inference(self):
        for bad in [np.zeros((512, 512, 3)), self.frame[::2, ::2]]:
            with self.assertRaises(ValueError):
                self.sensor.observe_directions(bad, yaw=0, pitch=0, tick=0)
        with self.assertRaises(ValueError):
            self.observe(float('nan'))
        self.predict.assert_not_called()

    def test_unrendered_frame_abstains(self):
        self.frame.fill(0)
        for d in self.observe()['directions']:
            self.assertFalse(d['valid'])
            self.assertIsNone(d['lava_risk'])
            self.assertIsNone(d['water_risk'])
            self.assertEqual(d['state'], 'unknown')
        self.predict.assert_not_called()

    def test_one_block_step_has_distinct_walk_and_jump_scores(self):
        self.maps[224] = self.maps[476] = plane(-1.)
        front = self.observe()['directions'][1]
        self.assertAlmostEqual(front['step_up_blocks'], 1., delta=.02)
        self.assertIn('step', front['hazards'])
        self.assertLess(front['passability'], front['by_action']['forward_jump'])

    def test_projected_left_right_and_mirror(self):
        for z in self.maps.values():
            z[:, 346:] *= 3.
        left, front, right = self.observe()['directions']
        self.assertEqual(right['state'], 'danger')
        self.assertEqual(left['state'], 'pass')
        for z in self.maps.values():
            z[:] = z[:, ::-1]
        self.assertEqual(self.observe()['directions'][0]['state'], 'danger')

    def test_central_support_does_not_hide_side_drop(self):
        for z in self.maps.values():
            z[:, 310:] *= 3.
        lane = self.observe()['directions'][1]
        self.assertIn('side_drop', lane['hazards'])
        self.assertEqual(lane['state'], 'danger')

    def test_spatial_jump_vs_continuous_slope(self):
        self.maps[224][:394] *= 4.
        self.maps[476][:394] *= 1.6
        result = self.check(pose())
        self.assertEqual(result['verdict'], 'block')
        e = result['observation']['stride']
        self.assertIn('gap', e['hazards'])
        self.assertTrue(e['conflict'])
        self.maps[224] = plane(3.)
        checked = self.check(pose(8))
        self.assertEqual(checked['verdict'], 'pass')
        self.assertIn('supported_descent', checked['observation']['stride']['reasons'])

    def test_opposite_wall_cannot_confirm_occluded_landing(self):
        # Shallow central estimate with a gap on the left edge and a higher
        # surface beyond it. Keep both conflict and flank evidence on retry.
        self.maps[224] = plane(3.)
        self.maps[476] = plane(-.3)
        self.maps[476][390:] = plane(.85)[390:]
        for z in self.maps.values():
            z[:, :140] = plane(5.)[:, :140]
        first = self.check(pose())
        self.assertEqual(first['verdict'], 'inspect')
        second = self.check(pose(8, 15))
        self.assertEqual(second['verdict'], 'unknown')
        self.assertIn('occluded_landing', second['observation']['stride']['reasons'])

    def test_torso_and_low_ceiling(self):
        for z in self.maps.values():
            z[:] = np.minimum(z, .8)
        self.assertTrue(self.observe()['directions'][1]['wall_blocked'])
        for z in self.maps.values():
            z[:] = plane()
            z[:90] = .8
        d = self.observe()['directions'][1]
        self.assertTrue(d['low_ceiling'])
        self.assertLess(d['headroom_blocks'], 1.8)

    def test_water_lava_sky_and_muted_wood(self):
        for rgb, hazard in [((35, 63, 178), 'water'), ((232, 93, 10), 'lava')]:
            self.frame[310:420, 243:267] = rgb
            self.assertIn(hazard, self.observe()['directions'][1]['hazards'])
        self.frame[310:420, 243:267] = (185, 115, 52)
        self.frame[:220] = (145, 194, 247)
        self.assertEqual(self.observe()['directions'][1]['state'], 'pass')

    def test_water_curtain_masks_geometry_but_keeps_the_veto(self):
        self.frame[197:420, 145:370] = (35, 63, 178)
        for z in self.maps.values():
            z[:] = .8
        front = self.observe()['directions'][1]
        self.assertEqual(front['hazards'], ['water'])
        self.assertIn('water_occlusion', front['reasons'])
        for key in ('wall_blocked', 'headroom_blocks', 'low_ceiling', 'drop_blocks',
                    'step_up_blocks', 'lava_risk'):
            self.assertIsNone(front[key])
        self.assertEqual(self.check(pose())['verdict'], 'block')
        self.frame[:260] = (85, 110, 80)
        self.assertTrue(self.observe()['directions'][1]['wall_blocked'])

    def test_single_missing_view_does_not_pass_or_loop(self):
        self.maps[224] = None
        self.assertEqual(self.check(pose())['verdict'], 'inspect')
        self.assertEqual(self.check(pose(8, 15))['verdict'], 'unknown')
        self.assertIsNone(self.gate.pending)
        self.gate.reset()
        self.check(pose())
        self.assertEqual(self.check(pose(8))['trigger'], 'no_new_view')

    def test_narrow_lava_beyond_walk_footprint(self):
        # Occlusion leaves a thin horizontal stripe around 2.55 blocks.
        self.frame[328:336, 238:274] = (232, 93, 10)
        self.frame[328:336, 250:262] = (48, 60, 30)
        front = self.observe()['directions'][1]
        self.assertEqual(front['lava_risk'], 0.)
        self.assertEqual(front['state'], 'pass')
        jump = front['jump_details']['forward_jump']
        self.assertIn('lava', jump['hazards'])
        self.assertEqual(jump['lava_risk'], 1.)
        self.assertLess(front['by_action']['forward_jump'], front['passability'])

    def test_scattered_orange_specks_do_not_form_a_pool(self):
        self.frame[320:434:12, 218:294:12] = (236, 94, 15)
        for lane in self.observe()['directions']:
            self.assertEqual(lane['lava_risk'], 0.)
            self.assertNotIn('lava', lane['jump_details']['sprint_jump']['hazards'])

    def test_jumps_and_flank_always_recheck_but_nearby_walk_can_reuse(self):
        self.check(pose(yaw=179), 'forward')
        self.assertEqual(self.check(pose(8, yaw=-179), 'forward')['status'], 'reuse')
        for t in (16, 24):
            self.assertEqual(self.check(pose(t))['status'], 'call')
        result = self.check(pose(32), side='right')
        self.assertEqual(result['observation']['view_yaw'], 45)
        result = self.check(pose(40), 'sprint_jump')
        self.assertGreater(result['observation']['stride']['landing_distance'], 3)

    def test_tracking_rightward_velocity_in_minecraft_coordinates(self):
        self.check(pose())
        next_frame = self.check(pose(8, x=-.6))
        self.assertGreater(next_frame['observation']['view_yaw'], 0)

    def test_airborne_history_and_episode_boundary(self):
        self.maps[224] = self.maps[476] = plane(3.)
        self.assertEqual(self.check(pose())['verdict'], 'block')
        self.maps[224] = self.maps[476] = plane()
        check = self.check(pose(8, y=65, x=1))
        self.assertEqual(check['verdict'], 'unknown')
        self.gate.reset()
        self.assertEqual(self.check(pose(8, y=65, x=1))['verdict'], 'pass')

    def test_arbiter_uses_new_image_even_before_look_level(self):
        self.maps[224] = plane(3.)
        agent = SimpleNamespace(depth_gate=self.gate, nav_log={}, side=None,
                                proposal=SimpleNamespace(action='forward_jump'),
                                _arbitrate=Mock(return_value='forward_jump'),
                                _cancel_stride=Mock(), _yield_or_turn=Mock(return_value='turn_left_big'))

        def decide(p, action):
            agent.proposal.action = action
            return UnifiedPolicy._safe_action(agent, self.frame, {}, p, None, 'clear', None)
        self.assertEqual(decide(pose(), 'forward_jump'), 'look_down')
        self.assertEqual(decide(pose(8, 15), 'look_level'), 'look_level')
        self.assertEqual(decide(pose(16), 'forward_jump'), 'forward_jump')
        self.assertEqual(agent.nav_log['depth']['trigger'], 'checked_landing')
        self.assertEqual(self.predict.call_count, 4)

    def test_water_veto_precedes_depth(self):
        result = self.gate.check(self.frame, pose(), 'forward', 'block', 'water')
        self.assertEqual(result['status'], 'veto')
        self.predict.assert_not_called()


if __name__ == '__main__':
    unittest.main()
