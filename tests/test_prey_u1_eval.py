import unittest
from scripts.prey_u1_eval import match, iou


class Matching(unittest.TestCase):
    def test_unique_and_confidence_order(self):
        gt = [('cow',.5,.5,.2,.2),('sheep',.6,.5,.2,.2)]
        low = [.51,.5,.2,.2,.4]
        high = [.5,.5,.2,.2,.9]
        self.assertEqual(match([low,high],gt), {1})
        self.assertEqual(match([],gt), {0,1})
        self.assertEqual(match([high],[]), set())

    def test_geometry(self):
        self.assertAlmostEqual(iou([.5,.5,.2,.2],[.5,.5,.2,.2]),1.)
        self.assertEqual(iou([.1,.1,.1,.1],[.9,.9,.1,.1]),0.)

class FCOSFilter(unittest.TestCase):
    def test_prey_only(self):
        from scripts.prey_u1_fcos import FCOSPrey
        from unittest.mock import Mock
        detector = FCOSPrey.__new__(FCOSPrey)
        box = [.4,.4,.1,.1,.8]
        detector.labeled = Mock(return_value=[box+[c] for c in
            ['cow','sheep','chicken','pig','skeleton','creeper','spider','enderman','zombie']])
        self.assertEqual(detector.candidates(None,.17),[box]*4)
        detector.labeled.assert_called_once_with(None,.17)
