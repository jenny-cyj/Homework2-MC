"""Controlled approach keeps the original safety and inventory gates."""
import unittest
from unittest.mock import Mock, patch

from mc_rl.unified import ControlledHuntDay, UnifiedDay, build_unified


class ControlledHuntTests(unittest.TestCase):
    def setUp(self):
        self.a = ControlledHuntDay(Mock(), Mock())
        self.a.stage = self.a.active = 'hunt'
        self.a.phase = 'close_in'
        self.a.lock = 3
        self.a.target = (.55,.52,.05,.06,.8,0)
        self.s = dict(ticks=100,pitch=18.)

    def test_walk_retains_bearing_lock_and_climb(self):
        goal = self.a._goal('forward_jump', self.s)
        self.assertEqual((goal.skill,goal.lock,goal.far),('chase',3,False))
        self.assertAlmostEqual(goal.offset,.05)
        self.a.climb_until = 108
        self.assertTrue(self.a._goal('forward_jump', self.s).elevated)
        self.a.phase = 'pickup'
        self.assertEqual(self.a._goal('forward',self.s).skill,'pickup')
        self.a.stage = 'rescue'
        self.assertEqual(self.a._goal('forward',self.s).skill,'escape')

    def test_wait_until_reticle_points_inside_body(self):
        self.a.prey.detector.small_prey = True
        self.a.feedback = []
        self.a.previous = 'noop'
        self.a.target = (.53,.55,.39,.31,.8,0)
        self.assertEqual(self.a.choose_pursuit(self.s,self.a.target),'look_down')
        self.assertGreater(self.a.aim_camera[0],0)
        self.assertEqual(self.a.strikes,0)
        self.a.target = (.50,.48,.39,.31,.8,0)
        self.assertEqual(self.a.choose_pursuit(self.s,self.a.target),'attack')

    @patch('mc_rl.unified.DayVision')
    def test_opt_in(self, vision):
        self.assertIs(type(build_unified()),UnifiedDay)
        self.assertIs(type(build_unified(controlled_hunt=True)),ControlledHuntDay)
