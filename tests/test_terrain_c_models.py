import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from mc_rl.day_navigation import Step, WaterState
from mc_rl.terrain_c import VARIANTS, attach, manifest, verify


class TerrainModels(unittest.TestCase):
    def setUp(self):
        self.pose = Step(0, 0, 64, 0, 0, 0)
        self.frame = np.full((512, 512, 3), (70, 105, 42), np.uint8)
        self.state = dict(air=300., pitch=0., yaw=0., y=64.)

    def test_complete_manifest_and_mismatch(self):
        self.assertEqual(set(VARIANTS), {'DA476', 'S3_DA', 'S2'})
        self.assertEqual(manifest('S2'), manifest('S3_DA'))
        full, simple = manifest('S3_DA'), manifest('DA476')
        self.assertEqual(set(full) - set(simple), {'c3/seg.pt', 'c3/model.safetensors'})
        self.assertEqual(len(simple), 5)
        with TemporaryDirectory() as tmp:
            Path(tmp, 'prey.torchscript').write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'prey.torchscript'):
                verify(tmp, {'prey.torchscript': simple['prey.torchscript']})

    @patch('mc_rl.terrain_c._load_s3')
    @patch('mc_rl.terrain_c.load_depth_infer')
    def test_direct_has_no_segmentation_or_low_resolution_pass(self, load, segment):
        agent = attach(SimpleNamespace(), 'DA476')
        agent.depth_gate.infer(self.frame, 0)
        load.return_value.assert_called_once_with(self.frame, 0, side=476)
        segment.assert_not_called()
        with self.assertRaises(ValueError):
            attach(agent, 'D3')
        load.assert_called_once()

    @patch('mc_rl.terrain_c._load_s3')
    @patch('mc_rl.terrain_c.load_depth_infer')
    def test_cascade_uses_one_model_and_confirms_boundary_and_missing_depth(self, load, segment):
        agent = attach(SimpleNamespace(), 'S3_DA')
        load.assert_called_once()
        segment.assert_called_once()
        for fast, expected in [(1.99, [224]), (2., [224, 476]), (None, [224, 476]),
                               (float('nan'), [224, 476])]:
            infer = load.return_value
            infer.reset_mock()
            infer.side_effect = [fast, 3.]
            height = agent.depth_gate.infer(self.frame, 0)
            self.assertEqual(height, 3. if len(expected) == 2 else fast)
            self.assertEqual([call.kwargs['side'] for call in infer.call_args_list], expected)

    @patch('mc_rl.terrain_c.load_depth_infer')
    def test_history_does_not_cross_episode_boundary(self, load):
        agent = attach(SimpleNamespace(), 'DA476')
        water = WaterState()
        self.frame[330:350, 200:290] = (208, 82, 14)
        self.assertTrue(agent.sensor(self.frame, self.state, self.pose, None, water, 1.8).hot)
        self.frame[:] = (70, 105, 42)
        self.frame[332:336, 200:220] = (208, 82, 14)
        later = Step(4, 0, 64, 0, 0, 0)
        self.assertTrue(agent.sensor(self.frame, self.state, later, self.pose, water, 1.8).temporal_heat)
        self.assertFalse(agent.sensor(self.frame, self.state, later, None, WaterState(), 1.8).hot)

    @patch('mc_rl.terrain_c.load_depth_infer')
    def test_s3_checks_hot_fragments_and_skips_water(self, load):
        probs = np.zeros((8, 128, 128), np.float32)
        probs[1] = 1.
        segment = Mock(return_value=probs)
        with patch('mc_rl.terrain_c._load_s3', return_value=segment):
            agent = attach(SimpleNamespace(), 'S3_DA')
        self.frame[332:336, 200:220] = (208, 82, 14)
        terrain = agent.sensor(self.frame, self.state, self.pose, None, WaterState(), 1.8)
        self.assertEqual((terrain.hot, terrain.heat_source), (True, 'seg_fragment'))
        self.frame[300:] = (28, 65, 188)
        terrain = agent.sensor(self.frame, self.state, self.pose, None, WaterState(), 1.8)
        self.assertTrue(terrain.path)
        self.assertFalse(terrain.segmented)
        segment.assert_called_once()


if __name__ == '__main__':
    unittest.main()
