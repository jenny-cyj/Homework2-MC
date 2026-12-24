"""Contract tests that do not require optional SAM 2 or BoT-SORT installations."""
import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.visual_tracking import BotPrey, MaskPrey, iou
from scripts.rgb_hunt import schedule


class VisualTrackingTests(unittest.TestCase):
    def setUp(self):
        self.detector = Mock()
        self.frame = np.zeros((512,512,3),np.uint8)
        self.a = [.5,.5,.2,.2,.85]
        self.b = [.21,.6,.2,.22,.9]

    def step(self,agent,t,*boxes):
        self.detector.candidates.return_value = list(boxes)
        agent.state = dict(ticks=t,yaw=0.,pitch=0.)
        agent.strike = -100
        return agent.candidates(self.frame,.16)

    def test_schedule(self):
        for v in ('T3','T4'):
            self.assertEqual(schedule(v),[dict(c,version=v) for c in schedule('T1')])

    def test_bot_follows_id_across_permutation_and_rejects_replacement(self):
        agent = BotPrey(self.detector)
        tracker = Mock()
        agent.start = Mock(return_value=tracker)
        def track(identity,index):
            return [0,0,100,100,identity,.9,0,index]
        tracker.update.side_effect = [[track(4,1),track(7,0)],[track(4,0),track(7,1)],
                                      [track(4,0)],[],[track(33,0)]]
        self.assertEqual(self.step(agent,0,self.a,self.b),[self.a])
        self.assertEqual(self.step(agent,2,self.b,self.a),[self.a])
        self.assertFalse(self.step(agent,4,self.b))
        self.assertFalse(self.step(agent,6))
        self.assertEqual(self.step(agent,28,self.b),[self.b])
        self.assertEqual(agent.start.call_count,2)
        self.assertEqual(agent.identity,33)

    def test_mask_follows_overlap_not_confidence(self):
        agent = MaskPrey(self.detector)
        agent.stream_type = Mock()
        agent.stream_type.return_value.advance.return_value = self.a[:4]
        self.assertEqual(self.step(agent,0,self.a),[self.a])
        self.assertEqual(self.step(agent,2,self.b,self.a),[self.a])
        self.assertFalse(self.step(agent,4,self.b))
        self.assertTrue(agent.event['rejected'])
        agent.clear()
        self.assertIsNone(agent.stream)
        self.assertFalse(self.step(agent,6))

    def test_mask_bridge_is_bounded_and_never_initialises(self):
        agent = MaskPrey(self.detector)
        agent.stream_type = Mock()
        agent.stream_type.return_value.advance.return_value = self.a[:4]
        self.assertFalse(self.step(agent,0))
        agent.stream_type.assert_not_called()
        self.step(agent,2,self.a)
        for t in (4,6,8):
            self.assertEqual(self.step(agent,t),[self.a[:4]+[.24]])
        self.assertFalse(self.step(agent,10))
        agent.stream_type.return_value.advance.return_value = None
        self.assertFalse(self.step(agent,12,self.a))

    def test_overlap(self):
        self.assertAlmostEqual(iou(self.a,self.a),1.)
        self.assertEqual(iou(self.a,self.b),0.)

    def test_flipped_game_frame_preserves_pixel_order(self):
        import torch
        from mc_rl.visual_tracking import image_tensor
        frame = self.frame[::-1]
        frame[0,0] = [200,40,20]
        result = image_tensor(frame,'cpu')
        self.assertEqual(tuple(result.shape),(1,3,512,512))
        torch.testing.assert_close(result[0,:,0,0],torch.tensor([200.,40.,20.])/255)
        torch.testing.assert_close(result[0,:,-1,0],torch.zeros(3))
