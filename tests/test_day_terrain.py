"""Check terrain rules separately from in-game scores."""
import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.day_terrain import TerrainDay, jungle_bark, shore
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv


class TerrainTests(unittest.TestCase):
    def setUp(self):
        base = MockSurviveEnv(privileged=False)
        self.addCleanup(base.close)
        raw = base.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(raw))
        self.s = snapshot(raw, mem)
        self.s.update(yaw=0, pitch=0, y=65, x=.5, z=.5)
        self.pov = np.full((512,512,3), (70,125,42), dtype=np.uint8)
        self.agent = TerrainDay(Mock(), Mock())
        self.agent.vision.candidates.return_value = []
        self.agent.prey.candidates.return_value = []

    def act(self, **updates):
        s = dict(self.s, **updates)
        action = self.agent.choose({'pov':self.pov}, s)
        self.assertTrue(action_mask(s)[MACRO_INDEX[action]])
        return action

    def test_jungle_close_and_leaf_occlusion(self):
        self.pov[:] = (52,41,16)
        self.pov[:,224:288] = (22,70,14)
        self.assertTrue(jungle_bark(self.pov))
        self.assertEqual(self.act(z=.7), 'look_down')
        self.assertEqual(self.act(z=.7, pitch=15), 'chop')
        self.assertEqual(self.agent.jungle_column, (.5,1.5))
        self.pov[:] = (110,78,55)
        self.assertFalse(jungle_bark(self.pov))
        self.agent.reset()
        self.assertIsNone(self.agent.jungle_column)

    def test_choose_dry_ground(self):
        self.assertFalse(shore(self.pov,65))
        self.pov[:] = (210,204,142)
        self.assertTrue(shore(self.pov,63))
        self.pov[:] = (15,40,180)
        self.assertTrue(shore(self.pov,68))
        self.act(ticks=8000, pitch=75)
        self.assertEqual(self.act(ticks=8008, pitch=75), 'look_level')
        self.assertIsNone(self.agent.shaft)
        self.assertEqual(self.agent.relocations, 1)
        self.pov[:] = (70,125,42)
        for i in range(16):
            if self.act(ticks=8016+8*i, pitch=0 if i<7 else 75) == 'dig_down':
                break
        self.assertEqual(self.agent.shaft,65)

    def test_flooded_shaft_rescues_are_bounded(self):
        self.agent.retired = True
        for i in range(3):
            self.agent.shaft = 64
            self.agent.dig_tries = 4
            self.act(air=250,y=61)
            self.assertEqual(self.agent.stage,'surface')
            if i<2:
                self.assertIsNone(self.agent.shaft)
                self.assertEqual(self.agent.dig_tries,0)
        self.assertEqual(self.agent.rescues,2)
        self.assertEqual(self.agent.shaft,64)

    def test_bank_detour_and_deadline(self):
        self.agent.hunting = True
        self.pov[:] = (18,39,198)
        for i in range(7):
            self.agent.scan_left = 0
            self.act(ticks=1000+8*i)
        self.assertEqual(self.agent.bank_count,7)
        self.assertFalse(self.agent.retired)
        self.pov[:] = (70,125,42)
        self.assertEqual(self.act(ticks=1072),'forward_jump')
        self.act(ticks=8000)
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.agent.stop_reason,'time')

    def test_risk_override(self):
        self.agent.hunting = True
        self.assertEqual(self.act(damage_recent=4,ticks=1200),'look_down')
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.agent.risk_reason,'damage')
        self.assertEqual(self.agent.stop_reason,'damage')

    def test_wood_grace_only_for_active_work(self):
        from mc_rl.day_grace import GraceDay
        self.agent = GraceDay(self.agent.vision, self.agent.prey)
        self.agent.phase = 'approach'
        self.act(ticks=4000)
        self.assertEqual(self.agent.WOOD_LIMIT,4800)
        self.assertEqual(self.agent.stage,'wood')
        self.act(ticks=4800)
        self.assertEqual(self.agent.stage,'hunt')
        self.agent.reset()
        self.assertEqual(self.agent.WOOD_LIMIT,4000)
        self.agent.phase = 'scan'
        self.act(ticks=4000)
        self.assertEqual(self.agent.stage,'hunt')
        self.agent.reset()
        self.agent.phase = 'chop'
        self.act(ticks=4000,life=8)
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.agent.WOOD_LIMIT,4000)

    def test_visible_water_at_left_edge(self):
        from mc_rl.day_dry import DryDay, wet_edge
        self.agent = DryDay(self.agent.vision, self.agent.prey)
        self.pov[:,:64] = (25,60,192)
        self.assertFalse(shore(self.pov,64))
        self.assertTrue(wet_edge(self.pov,64))
        self.assertEqual(self.act(ticks=8000,pitch=75,y=64),'look_level')
        self.assertEqual(self.agent.edge_checks,1)
        self.assertIsNone(self.agent.shaft)
        self.pov[:] = (70,125,42)
        self.assertFalse(wet_edge(self.pov,64))
        self.assertTrue(wet_edge(self.pov,63))
        self.assertEqual(self.act(ticks=8008,y=64),'forward_jump')
        self.agent.reset()
        self.assertEqual(self.agent.inland_left,0)
        self.assertEqual(self.agent.edge_checks,0)
