"""Detection contract tests do not require Ultralytics or model weights."""
import unittest
from unittest.mock import Mock
import numpy as np
from mc_rl.yolo_trunk import YoloTrunk, select_trunk


class TrunkTest(unittest.TestCase):
    def test_no_target(self):
        self.assertIsNone(select_trunk([]))
        self.assertIsNone(select_trunk([[.5, .5, .3, .2, .18]]))

    def test_choose_central_target_and_cover_crosshair(self):
        near = [.5, .5, .4, .4, .8]
        side = [.9, .5, .1, .1, .98]
        self.assertEqual(select_trunk([side, near]), (*near, True))
        self.assertEqual(select_trunk([side]), (*side, False))

    def test_rgb_to_bgr(self):
        detector = YoloTrunk.__new__(YoloTrunk)
        detector.device = 'cpu'
        detector.size = 512
        detector.model = Mock()
        result = Mock()
        result.boxes.xywhn = np.array([[.5, .5, .2, .4]])
        result.boxes.conf = np.array([.7])
        detector.model.predict.return_value = [result]
        rgb = np.array([[[1, 2, 3]]], dtype=np.uint8)
        self.assertEqual(detector.detect(rgb), (.5, .5, .2, .4, .7, True))
        self.assertEqual(detector.model.predict.call_args.kwargs['source'].tolist(), [[[3, 2, 1]]])
