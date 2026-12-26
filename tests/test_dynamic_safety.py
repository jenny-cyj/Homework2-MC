"""Focused regressions for the U2 death cases. No game clients required."""
import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.dynamic_day import DynamicDay
from mc_rl.features import snapshot
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.terrain_observation import Terrain
from survive_day.eval import AgentEnvView


class SafetyTests(unittest.TestCase):
    def setUp(self):
        empty = Mock()
        empty.candidates.return_value = []
        self.a = DynamicDay(empty, empty, Mock(return_value=[]))
        self.a.sensor = Mock(return_value=Terrain())
        self.s = dict(snapshot({}), y=64., failed_places=0)
        self.pov = np.full((512,512,3), (60,110,50), np.uint8)

    def step(self, **kw):
        self.s.update(kw)
        move = self.a.choose({'pov':self.pov}, self.s)
        self.s['ticks'] += 8
        return move

    def test_327419_route_reopens_only_after_dry_progress(self):
        self.a.retired, self.a.risk_reason = True, 'no_dry_route'
        self.a.sensor.return_value = Terrain(mode='bank',path=True)
        self.assertIn(self.step(ticks=616), ('turn_left_big','turn_right_big'))
        self.assertEqual(self.a.phase, 'route_retry')
        self.assertFalse(self.a.withdrawing)
        self.a.sensor.return_value = Terrain()
        self.assertIn(self.step(), ('forward','forward_jump'))
        self.step(z=4)
        self.assertFalse(self.a.retired)
        self.assertEqual(self.a.stage, 'wood')
        self.assertTrue(self.a.nav_log['route_recovered'])

    def test_retry_is_bounded_and_health_preempts(self):
        self.a.retired, self.a.risk_reason = True, 'no_dry_route'
        self.step(ticks=616)
        self.step(ticks=776)
        self.assertTrue(self.a.withdrawing)
        self.assertNotEqual(self.a.phase, 'route_retry')
        self.a.reset()
        self.a.retired, self.a.risk_reason = True, 'no_dry_route'
        self.step(ticks=616,life=10)
        self.assertTrue(self.a.withdrawing)
        self.assertNotEqual(self.a.phase, 'route_retry')

    def test_late_shore_never_forces_dig(self):
        self.pov[:] = (30,50,190)
        self.a.sensor.return_value = Terrain(mode='bank',path=True)
        self.step(ticks=15200,pitch=70)
        self.assertIn(self.step(), ('turn_left_big','turn_right_big'))
        self.assertEqual(self.a.phase,'site_retry')
        for _ in range(36):
            self.assertNotIn(self.step(pitch=0), ('dig_down','forward','forward_jump'))

    def test_327416_cover_needs_confirmation_and_is_revoked_on_damage(self):
        self.step(ticks=9604, sealed=2, sky=0, pitch=-70, wooden_sword=1, hand='wooden_pickaxe')
        self.step(ticks=10504)
        self.assertEqual(self.a.phase,'inside')
        self.assertEqual(self.step(ticks=16870, life=17, damage_recent=3), 'look_level')
        self.assertFalse(self.a.safety.secure(16870))
        self.assertEqual(self.step(hand='wooden_pickaxe',pitch=0,food=17,meat=2), 'equip_sword')
        self.assertEqual(self.step(hand='wooden_sword'),'attack')
        self.assertEqual(self.step(), 'turn_right_big')
        self.step(ticks=17177, damage_recent=0)
        self.assertNotIn(self.a.phase, ('inside','consume','verify_cover'))
        self.assertEqual(self.a.stage,'shelter')

    def test_displacement_invalidates_seal_and_new_seal_recovers(self):
        self.step(ticks=12000,sealed=1,sky=0)
        self.assertEqual(self.a.phase,'verify_cover')
        self.step(ticks=12040)
        self.assertEqual(self.a.phase,'inside')
        self.step(x=5)
        self.assertFalse(self.a.safety.secure(12048))
        self.step(sealed=2)
        self.assertEqual(self.a.phase,'verify_cover')
        self.step(ticks=12120)
        self.assertEqual(self.a.phase,'inside')

    def test_327417_low_air_during_scan_and_obstructed_ascent(self):
        env = MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(env.close)
        obs, view = env.reset(), AgentEnvView(env)
        obs['pov'] = self.pov
        self.a.sensor.return_value = Terrain(mode='water')
        self.a(obs,view)
        self.assertEqual(self.a.stage, 'rescue')
        for i in range(1, 57):
            obs['life_stats']['air'] = 120-i
            cmd = self.a(obs,view)
            self.assertTrue(cmd['jump'])
            self.assertEqual(self.a.mem.ticks-len(self.a.queue), i+1)
            if i >= 8:
                self.assertEqual(self.a.phase, 'surface')
            if i == 16:
                self.assertTrue(cmd['forward'])
        obs['life_stats']['air'] = 300
        self.a.sensor.return_value = Terrain()
        for _ in range(9):
            cmd = self.a(obs,view)
        self.assertNotEqual(self.a.phase,'surface')
        self.assertIsNone(self.a.ascent)
