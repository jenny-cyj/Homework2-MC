import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.features import snapshot
from mc_rl.focus import FocusPrey
from mc_rl.terrain_observation import Terrain
from mc_rl.unified import UnifiedDay
from mc_rl.unified_skills import Explore


class HerdTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((512,512,3),(130,84,87),np.uint8)
        self.detector = Mock(small_prey=True)
        self.explore = Explore(self.detector,Mock(return_value=[]))
        self.explore.reset()
        self.s = dict(snapshot({}),wooden_pickaxe=1,wooden_sword=1,hand='wooden_sword',y=64.)
        self.a = [.50,.50,.05,.05,.65]
        self.b = [.58,.50,.05,.05,.95]

    def survey(self,tick,boxes):
        self.s['ticks'] = tick
        self.detector.candidates.return_value = boxes
        return self.explore.survey(self.im,self.s,True,False)

    def test_one_blank_frame(self):
        self.assertIsNone(self.survey(0,[self.a]))
        self.assertIsNone(self.survey(8,[]))
        self.assertEqual(self.explore.step(self.im,self.s).action,'noop')
        self.assertEqual(self.survey(16,[self.a]),'hunt')

    def test_two_blanks_or_expired(self):
        for t,boxes in [(0,[self.a]),(8,[]),(16,[]),(24,[self.a]),(56,[self.a])]:
            self.assertIsNone(self.survey(t,boxes))

    def test_different_pig_and_camera_rotation(self):
        self.assertIsNone(self.survey(0,[self.a]))
        self.assertIsNone(self.survey(8,[self.b]))
        self.s['yaw'] += 40
        self.assertIsNone(self.survey(16,[self.b]))

    def test_handoff_despite_ranking_change(self):
        agent = UnifiedDay(Mock(),self.detector,Mock(return_value=[]))
        agent.sensor = Mock(return_value=Terrain())
        for t,boxes in [(0,[self.a]),(8,[self.a,self.b])]:
            self.detector.candidates.return_value = boxes
            self.s['ticks'] = t
            agent.choose({'pov':self.im},self.s)
        self.assertEqual(agent.stage,'hunt')
        self.assertEqual(agent.target[0],self.a[0])

    def test_occlusion_then_reappearance(self):
        tracker = FocusPrey(self.detector)
        tracker.strike = -100
        tracker.state = self.s
        tracker.handoff = (0,self.a)
        def step(t,boxes):
            self.s['ticks'] = t
            self.detector.candidates.return_value = boxes
            return tracker.candidates(self.im,.16)
        self.assertEqual(step(0,[self.a,self.b]),[self.a])
        self.assertFalse(step(2,[[.54,.5,.15,.05,.95]]))
        self.assertFalse(step(8,[self.b]))
        self.assertEqual(tracker.last[0],0)
        self.assertEqual(step(10,[self.b,self.a]),[self.a])

    def test_ordinary_detector_does_not_wait(self):
        self.detector.small_prey = False
        self.survey(0,[self.a])
        self.survey(8,[])
        self.assertIsNone(self.survey(16,[self.a]))
