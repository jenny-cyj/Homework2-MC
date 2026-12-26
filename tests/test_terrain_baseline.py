import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from mc_rl.day_navigation import Step, WaterState
from mc_rl.features import snapshot
from mc_rl.terrain_observation import Terrain, observe
from scripts.terrain_baseline import measure, sensor_for, still


class TerrainBaselineTests(unittest.TestCase):
    def setUp(self):
        self.pov = np.full((512, 512, 3), 95, dtype=np.uint8)
        self.state = dict(snapshot({}), ticks=8)
        self.pose = Step.here(self.state)

    def test_u2_and_plugin_have_same_rgb_contract(self):
        self.pov[200:420] = (40, 80, 160)
        expected = observe(self.pov, self.state, self.pose, None, WaterState(), 1.8, rgb=True)
        for name in ('u2', 'mc_rl.terrain_observation:observe'):
            water = WaterState()
            water.update = Mock(wraps=water.update)
            result, row = measure(sensor_for(name), self.pov, self.state, self.pose, None, water, 1.8)
            water.update.assert_called_once()
            self.assertEqual(result, expected)
            self.assertEqual(row['t'], 8)
            self.assertTrue(row['terrain']['wide'])

    def test_diagnostic_grade_and_no_repeat(self):
        sensor = Mock(return_value=Terrain(hot=True))
        result, row = measure(sensor, self.pov, self.state, self.pose, None, WaterState(), 1.8)
        sensor.assert_called_once()
        self.assertTrue(result.hot)
        self.assertEqual((row['level'], row['risk']), ('emergency', 'lava'))

    def test_wrong_plugin_return(self):
        with self.assertRaises(TypeError):
            measure(Mock(return_value={}), self.pov, self.state, self.pose, None, WaterState(), 1.8)
        with self.assertRaises(ValueError):
            sensor_for('typo')

    def test_new_history_per_image_and_no_resize(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.png'
            Image.fromarray(self.pov).save(path)
            sensor = Mock(wraps=sensor_for('lava-rgb'))
            a, b = still(sensor, path), still(sensor, path)
            self.assertEqual(a['sha256'], b['sha256'])
            self.assertIsNot(sensor.call_args_list[0][0][4], sensor.call_args_list[1][0][4])
            Image.fromarray(self.pov[:256]).save(path)
            with self.assertRaises(ValueError):
                still(sensor, path)
