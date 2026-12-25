import unittest
from unittest.mock import patch

import numpy as np

from mc_rl.coal_vision import detect
from mc_rl.unified_skills import visible_coal


class CoalTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((512,512,3), 96, np.uint8)

    def test_plain(self):
        self.assertEqual(detect(self.rgb), [])
        self.assertIsNone(visible_coal(self.rgb, detect))

    def test_type(self):
        for frame in (self.rgb[:16], self.rgb.astype(float)):
            with self.assertRaises(ValueError):
                detect(frame)

    def test_flecks(self):
        for x in range(240,272,8):
            for y in range(240,272,8):
                self.rgb[y:y+4,x:x+4] = 36
        before = self.rgb.copy()
        kind, box, score = detect(self.rgb)[0]
        self.assertEqual(kind, 'coal_ore')
        self.assertTrue(box[0] <= 256 <= box[2])
        self.assertGreaterEqual(score, .8)
        self.assertIsNotNone(visible_coal(self.rgb, detect))
        np.testing.assert_array_equal(self.rgb, before)

    @patch('mc_rl.coal_vision._candidate',return_value=(.8,4,4,32))
    def test_clip_and_shadow(self, _):
        self.assertEqual(detect(self.rgb)[0][1], (0,0,20,20))
        self.rgb[:6] = 67
        self.assertEqual(detect(self.rgb), [])

    @patch('mc_rl.coal_vision._candidate',return_value=(.799,256,256,32))
    def test_threshold(self, _):
        self.assertEqual(detect(self.rgb), [])

    def test_unified_injection(self):
        from mc_rl.unified import build_unified
        with patch('mc_rl.unified.DayVision'):
            agent = build_unified(minerals=detect)
        for name in ('explore', 'mine'):
            self.assertIs(agent.skills[name].minerals, detect)

    def test_real_skill_near_far(self):
        from mc_rl.unified_skills import SurfaceMine
        s = dict(ticks=0, coal=0, torch=0, wooden_pickaxe=1, hand='wooden_pickaxe',
                 x=0, y=65, z=0, yaw=0, pitch=0)
        skill = SurfaceMine(detect)
        for side,expected in [(32,'forward'), (128,'chop')]:
            skill.start(s)
            with patch('mc_rl.coal_vision._candidate',return_value=(1.,256,256,side)):
                self.assertEqual(skill.step(self.rgb,s).action, expected)
