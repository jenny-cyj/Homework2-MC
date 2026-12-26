"""Device selection without requiring weights or a GPU. Test water evidence separately."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mc_rl.day_vision import DayVision
from mc_rl.day_navigation import Step, WaterState
from mc_rl.day_safety import GroundView
from mc_rl.graded_agent import RGBNavigation, grade


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((512,512,3),dtype=np.uint8)
        self.frame[0,0] = [255,128,0]

    @patch('torch.cuda.is_available',return_value=False)
    @patch('torch.jit.load')
    def test_auto_cpu_preserves_rgb_and_decode(self,load,available):
        model = DayVision('test',device='auto')
        self.assertEqual(model.device.type,'cpu')
        net = load.return_value.eval.return_value
        net.return_value = torch.tensor([[[256.],[256.],[128.],[64.],[.75]]])
        self.assertEqual(model.candidates(self.frame),[[.5,.5,.25,.125,.75]])
        x, = net.call_args.args
        self.assertEqual(x.shape,(1,3,512,512))
        np.testing.assert_allclose(x[0,:,0,0],[1.,128/255,0.])
        with self.assertRaises(ValueError):
            model.candidates(self.frame[:64])

    @patch.dict(os.environ,MC_YOLO_DEVICE='cpu')
    @patch('torch.jit.load')
    def test_explicit_device_wins_and_does_not_hide_errors(self,load):
        self.assertEqual(DayVision('test').device.type,'cpu')
        self.assertEqual(str(DayVision('test','cuda:1').device),'cuda:1')
        load.side_effect = RuntimeError('failed')
        with self.assertRaisesRegex(RuntimeError,'failed'):
            DayVision('test','cuda')

    @patch('torch.cuda.is_available',return_value=True)
    @patch('torch.jit.load')
    def test_auto_retries_cuda_load_on_cpu(self,load,available):
        load.side_effect = [RuntimeError('no space'),unittest.mock.Mock()]
        with self.assertWarns(RuntimeWarning):
            model = DayVision('test','auto')
        self.assertEqual([str(c.kwargs['map_location']) for c in load.call_args_list],
                         ['cuda','cpu'])
        self.assertEqual(model.device.type,'cpu')

    @patch('torch.cuda.is_available',return_value=True)
    @patch('torch.jit.load')
    def test_auto_retries_same_frame_on_cpu_once(self,load,available):
        model = DayVision('test','auto')
        with patch.object(model,'_predict',side_effect=[RuntimeError('device'),np.zeros((5,0))]) as f:
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(model.candidates(self.frame),[])
            self.assertIs(f.call_args_list[0].args[0],f.call_args_list[1].args[0])
        self.assertEqual(model.device.type,'cpu')
        with patch.object(model,'_predict',side_effect=RuntimeError('bad model')):
            with self.assertRaisesRegex(RuntimeError,'bad model'):
                model.candidates(self.frame)
        self.assertEqual(load.call_count,2)


class RGBTests(unittest.TestCase):
    def setUp(self):
        self.pov = np.full((512,512,3),(66,105,42),np.uint8)
        self.pose = Step(0,0,64,0,0,0)

    def risk(self, **options):
        terrain = RGBNavigation.sensor(self.pov,dict(air=300,y=64,pitch=0),self.pose,
                                       None,WaterState(),1.8,**options)
        return grade(terrain,self.pose)

    def test_lava_thin_strip_and_broad_ambiguous_pool(self):
        # A distant pool can span just two rows of 2x2 patches.
        self.pov[280:292,240:296] = (207,82,15)
        self.assertEqual(self.risk(lava_rgb=True), ('emergency','lava'))
        self.pov[260:400,200:340] = (191,95,45)
        self.assertEqual(self.risk(lava_rgb=True), ('emergency','lava'))

    def test_flower_and_beak_do_not_release_target(self):
        for rgb in ((197,45,10), (196,91,44), (211,102,47)):
            self.pov[280:304,240:268] = rgb
            self.assertEqual(self.risk(), ('emergency','lava'))
            self.assertEqual(self.risk(lava_rgb=True), ('clear',None))
        self.pov[345:415,206:312] = (207,82,15)
        self.assertEqual(self.risk(lava_rgb=True), ('emergency','lava'))

    def test_disjoint_blocks_and_unrelated_orange_support(self):
        for x in range(160,320,20):
            self.pov[300:308,x:x+8] = (207,82,15)
        self.assertTrue(GroundView(self.pov).lava())
        self.assertFalse(GroundView(self.pov,lava_rgb=True).lava())
        self.pov[340:364,230:254] = (197,45,10)
        self.assertFalse(GroundView(self.pov,lava_rgb=True).lava())

    def test_blue_sky_to_one_side_is_not_a_pool(self):
        self.pov[:390,:216] = [175,205,255]
        self.assertEqual(self.risk(),('clear',None))

    def test_edge_at_one_foot_slows_but_does_not_cancel(self):
        self.pov[394:,290:] = [175,205,255]
        self.assertEqual(self.risk(),('caution','side_edge'))

    def test_low_central_sky_still_blocks_forward(self):
        self.pov[306:428,210:296] = [147,172,214]
        self.assertEqual(self.risk(),('block','ledge'))

    def test_water_in_different_light_and_lava(self):
        for colour in ((48,63,185),(64,73,134),(100,111,227),(93,113,165)):
            self.pov[308:440,190:310] = colour
            self.assertEqual(self.risk(),('block','water'))
        self.pov[320:366,208:270] = (230,90,0)
        self.assertEqual(self.risk(),('emergency','lava'))
