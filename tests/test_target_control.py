"""Exercise the real skill -> arbitration -> repeat-one command path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from mc_rl.dynamic_day import DynamicDay
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.navigation_agent import build
from mc_rl.target_control import FEATURES, Command, TargetControl, TorchHeads
from mc_rl.terrain_observation import Terrain
from mc_rl.unified import UnifiedDay
from survive_day.eval import AgentEnvView


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.trunk, self.prey, self.ore = Mock(), Mock(), Mock()
        self.trunk.candidates.return_value = []
        self.prey.candidates.return_value = [[.5, .5, .10, .15, .9]]
        self.ore.return_value = []
        self.env = MockSurviveEnv(action_repeat=1, privileged=False)
        self.addCleanup(self.env.close)
        self.view = AgentEnvView(self.env)
        self.obs = self.env.reset()
        self.obs['pov'] = np.full((512,512,3), (60,110,50), np.uint8)
        self.obs['location_stats'].update(ypos=64., pitch=0., yaw=0.)
        self.obs['inventory'].update(wooden_pickaxe=1, wooden_sword=1)
        self.obs['equipped_items']['mainhand']['type'] = 'wooden_sword'
        self.clear = Terrain(left=True, right=True)

    def agent(self, control=None, cls=DynamicDay):
        a = cls(self.trunk, self.prey, self.ore, target_control=control)
        a.sensor = Mock(return_value=self.clear)
        return a

    def tick(self, agent, count=1):
        for _ in range(count):
            cmd = agent(self.obs, self.view)
        return cmd

    def test_default_rule_shadow_and_zero_residual_match_per_tick(self):
        for cls in (DynamicDay, UnifiedDay):
            agents = [self.agent(ctrl, cls) for ctrl in (
                None, TargetControl(), TargetControl('direct', lambda f: Command('stay'), shadow=True),
                TargetControl('residual', lambda f: Command(camera=(0., 0.))))]
            for i in range(24):
                self.prey.candidates.return_value = [[.55, .5, .12, .14, .9]]
                cmds = [self.tick(a) for a in agents]
                for cmd in cmds[1:]:
                    np.testing.assert_equal(cmds[0], cmd)
            self.assertNotIn('control', agents[0].nav_log)
            self.assertTrue(agents[2].nav_log['control']['shadow'])
            self.assertEqual(agents[1].nav_log['control']['sent'], agents[3].nav_log['control']['sent'])

    def test_move_and_camera_with_real_queue(self):
        predictor = Mock(return_value=Command('left_jump', (1., -2.)))
        a = self.agent(TargetControl('direct', predictor))
        cmd = self.tick(a, 9)
        self.assertTrue(cmd['forward'] and cmd['left'] and cmd['jump'])
        np.testing.assert_equal(cmd['camera'], [1., -2.])
        self.assertEqual(a.phase, 'close_in')
        self.assertEqual(a.mem.ticks, 10)
        self.assertEqual(len(a.queue), 1)
        self.tick(a)
        predictor.assert_called_once()
        frame = predictor.call_args.args[0]
        self.assertEqual(frame.skill, 'hunt')
        self.assertEqual(frame.duration, 2)
        self.assertTrue(np.isfinite(frame.vector()).all())
        self.assertEqual(frame.vector().shape, (len(FEATURES),))
        trace = a.nav_log['control']
        self.assertEqual(len(trace['sent']), 2)
        self.assertEqual(trace['requested']['move'], 'left_jump')
        json.dumps(trace)

    def test_move_only_head_preserves_camera_and_ignores_attack(self):
        self.prey.candidates.return_value = [[.6,.5,.1,.14,.9]]
        base = self.agent()
        a = self.agent(TargetControl('direct', lambda f: Command('stay', (0.,0.), True),
                                     heads=('move',)))
        expected = self.tick(base, 9)
        actual = self.tick(a, 9)
        self.assertTrue(expected['forward'])
        self.assertFalse(actual['forward'] or actual['attack'])
        self.assertNotEqual(expected['camera'][1], 0.)
        np.testing.assert_equal(actual['camera'], expected['camera'])

    def test_residual_adds_to_visible_tracking_and_clamps(self):
        self.prey.candidates.return_value = [[.6,.5,.1,.14,.9]]
        a = self.agent(TargetControl('residual', lambda f: Command(camera=(20., -1.))))
        cmd = self.tick(a, 9)
        rule = a.nav_log['control']['rule']['camera']
        self.assertGreater(rule[1], 0)
        np.testing.assert_allclose(cmd['camera'], [3.,rule[1]-1.])

    def test_cancel_attack_does_not_create_cooldown(self):
        self.prey.candidates.return_value = [[.5,.5,.24,.25,.9]]
        predictor = Mock(return_value=Command(attack=False))
        a = self.agent(TargetControl('direct',predictor))
        cmd = self.tick(a,9)
        self.assertFalse(cmd['attack'])
        self.assertEqual(a.strikes,0)
        self.assertIsNone(a.engagement_strike)
        self.assertIsNone(a.swing_sample)
        predictor.return_value = Command(attack=True)
        self.assertTrue(self.tick(a,2)['attack'])
        self.assertEqual(a.last_attack,10)
        self.assertEqual(a.engagement_strike,10)
        self.tick(a,2)
        self.assertEqual(a.last_attack,10)
        self.assertEqual(a.nav_log['control']['masked'],'attack')

    def test_attack_requires_close_aligned_target(self):
        a = self.agent(TargetControl('direct',lambda f: Command(attack=True)))
        self.assertFalse(self.tick(a,9)['attack'])
        self.assertEqual(a.nav_log['control']['masked'],'attack')

    def test_invalid_or_missing_action_falls_back_to_rules(self):
        for output in (Command('back'), Command(camera=(float('nan'), 1.)), None, Command('right')):
            a = self.agent(TargetControl('direct', lambda f: output))
            a.sensor.return_value = Terrain()
            cmd = self.tick(a,9)
            self.assertTrue(cmd['forward'])
            self.assertFalse(cmd['right'])
            self.assertIn('fallback',a.nav_log['control'])

    def test_depth_inspection_wins_over_new_move_and_camera(self):
        self.prey.candidates.return_value = [[.76,.5,.12,.14,.9]]
        a = self.agent(TargetControl('direct',lambda f: Command('left_jump', (-3.,8.))))
        a.depth_gate = Mock()
        a.depth_gate.check.return_value = {'verdict':'inspect'}
        cmd = self.tick(a,9)
        self.assertFalse(cmd['forward'] or cmd['left'])
        self.assertEqual(a.nav_log['control']['override'],'check_ground')
        self.assertGreater(cmd['camera'][0],0)
        self.assertEqual(cmd['camera'][1],0)

    def test_emergency_cancels_queue_and_memory(self):
        pred = Mock(return_value=Command('right_jump'))
        a = self.agent(TargetControl('direct',pred))
        self.tick(a,9)
        trace = a.nav_log['control']
        pred.reset_mock()
        self.obs['life_stats']['air'] = 220
        self.tick(a)
        self.assertEqual(a.stage,'rescue')
        pred.assert_not_called()
        pred.reset.assert_called_once()
        self.assertEqual(len(trace['sent']),1)
        self.assertEqual(a.mem.ticks-len(a.queue),10)

    def test_blocked_moves_and_rescue_not_delegated(self):
        pred = Mock(return_value=Command('forward_jump'))
        a = self.agent(TargetControl('direct',pred))
        self.tick(a,10)
        pred.reset_mock()
        a.sensor.return_value = Terrain(open_below=True)
        self.assertFalse(self.tick(a)['forward'])
        self.assertEqual(a.phase,'yield_path')
        a.sensor.return_value = Terrain(hot=True)
        self.tick(a,2)
        self.assertEqual(a.stage,'rescue')
        pred.assert_not_called()

    def test_static_ore_and_trunk_approach_only(self):
        self.prey.candidates.return_value = []
        self.ore.return_value = [('coal_ore',(230,230,282,282),.9)]
        self.obs['equipped_items']['mainhand']['type'] = 'wooden_pickaxe'
        pred = Mock(return_value=Command('stay', (0.,1.)))
        a = self.agent(TargetControl('direct',pred,skills=('mine','wood')))
        self.assertFalse(self.tick(a,9)['forward'])
        self.assertEqual(pred.call_args.args[0].skill,'mine')
        self.ore.return_value = [('coal_ore',(190,190,322,322),.9)]
        self.assertTrue(self.tick(a,8)['attack'])
        pred.assert_called_once()
        self.obs['inventory'].update(wooden_pickaxe=0,wooden_sword=0)
        self.trunk.candidates.return_value = [[.50,.50,.16,.4,.9]]
        a.reset()
        cmd = self.tick(a)
        self.assertEqual(pred.call_args.args[0].skill,'wood')
        self.assertFalse(cmd['forward'])
        self.assertEqual(cmd['camera'][1],1.)
        self.assertIsNone(a.skills['wood'].controller.approach_from)

    def test_torch_heads_mask_unsafe_side_and_attack(self):
        class Fixed(torch.nn.Module):
            def forward(self, x):
                return (x.new_tensor([[0.,0.,1.,2.,9.,0.,0.,0.]]),
                        x.new_tensor([[0.,0.,1.,0.,0.]]),x.new_tensor([[0.,0.,0.,1.,0.]]),
                        x.new_tensor([[1.,0.,2.]]))
        a = self.agent(TargetControl('direct',TorchHeads(Fixed())))
        a.sensor.return_value = Terrain()
        cmd = self.tick(a,9)
        self.assertFalse(cmd['left'] or cmd['attack'])
        self.assertTrue(cmd['forward'] and cmd['jump'])
        self.assertEqual(cmd['camera'][1],1.)

    def test_reject_invalid_setup(self):
        with self.assertRaises(ValueError):
            TargetControl('residual')
        with self.assertRaises(ValueError):
            TargetControl(heads=('craft',))
        with self.assertRaises(ValueError):
            build('guard',target_control=TargetControl())

    def test_torchscript_course_loader(self):
        from scripts.unified_course import load_control, parse_args

        class Policy(torch.nn.Module):
            def forward(self, x):
                return torch.split(x[:, :21], [8,5,5,3], dim=1)

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'policy.pt'
            torch.jit.trace(Policy(), torch.zeros(1,len(FEATURES))).save(str(path))
            args = parse_args([tmp, '--control','residual','--policy',str(path),
                               '--heads','move','--shadow'])
            ctrl = load_control(args)
            a = self.agent(ctrl)
            self.assertTrue(self.tick(a,9)['forward'])
            self.assertEqual(ctrl.heads, {'move'})
            self.assertEqual(a.nav_log['control']['requested']['move'], 'keep')

    def test_lost_target_clears_policy_state(self):
        pred = Mock(return_value=Command())
        a = self.agent(TargetControl('direct',pred))
        self.tick(a,10)
        pred.reset_mock()
        self.prey.candidates.return_value = []
        self.tick(a)
        pred.reset.assert_called_once()
        pred.assert_not_called()
        self.assertNotIn('control',a.nav_log)
        self.assertIsNone(a.target_control.key)
