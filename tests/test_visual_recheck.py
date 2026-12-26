import unittest
import numpy as np
from mc_rl.visual_recheck import describe,reassociate,FOCAL

class Recheck(unittest.TestCase):
    def setUp(self):
        self.a=self.obs(0,0)
    def obs(self,t,yaw,dx=0,color=80,kind='wood'):
        im=np.full((512,512,3),color,np.uint8)
        return describe(t,kind,im,(240+dx,220,272+dx,292),yaw,0)
    def match(self,*items):
        return reassociate(self.a,items,20,stationary=True)
    def test_no_prediction(self):
        self.assertIsNone(self.match())
    def test_view_rotation(self):
        self.assertEqual(self.match(self.obs(20,45),self.obs(20,45,-FOCAL)),1)
    def test_wrap(self):
        self.assertEqual(self.match(self.obs(20,359)),0)
    def test_distractors(self):
        self.assertIsNone(self.match(self.obs(20,0,kind='coal'),self.obs(20,0,color=180)))
    def test_uncertain(self):
        self.assertIsNone(self.match(self.obs(20,1),self.obs(20,2)))
    def test_stale_or_moved(self):
        self.assertIsNone(self.match(self.obs(19,0)))
        self.assertIsNone(reassociate(self.a,[self.obs(61,0)],61,stationary=True))
        self.assertIsNone(reassociate(self.a,[self.obs(20,0)],20,stationary=False))

    def test_hint_is_diagnostic_only(self):
        from mc_rl.visual_recheck import hint_error_deg
        point = (256 - FOCAL, 256)
        self.assertAlmostEqual(hint_error_deg(self.a, point, 45, 0, 2, stationary=True), 0, places=5)
        self.assertIsNone(hint_error_deg(self.a, point, 45, 0, 2, stationary=False))
        self.assertIsNone(hint_error_deg(self.a, point, 45, 0, 61, stationary=True))
        self.assertIsNone(self.match())

    def test_invalid_box(self):
        with self.assertRaises(ValueError):
            self.obs(0, 0, -500)
