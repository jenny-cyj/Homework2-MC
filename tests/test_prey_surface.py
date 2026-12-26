import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image
from pathlib import Path
from mc_rl.prey_guard import GuardedPrey
from mc_rl.prey_surface import TerrainAwarePrey, continuous_stone
from mc_rl.unified import build_unified
from scripts.report_prey_review import labels


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((512,512,3),(60,130,40),np.uint8)
        self.box = [.5,.5,.25,.25,.85]
        self.raw = Mock()
        self.raw.candidates.return_value = [self.box]
        self.guard = TerrainAwarePrey.__new__(TerrainAwarePrey)
        GuardedPrey.__init__(self.guard,self.raw)
        self.guard.secondary = None
        self.guard.cutoff = .35
        self.guard.score = Mock(return_value=.8)

    def test_gray_animal_on_grass(self):
        self.rgb[192:320,192:320] = 100
        for threshold in (.30,.16):
            self.assertEqual(self.guard.candidates(self.rgb,threshold),[self.box])
        self.rgb[320:384,192:320] = 100
        for threshold in (.30,.16):
            self.assertEqual(self.guard.candidates(self.rgb,threshold),[])
        self.assertEqual(self.guard.rejected,2)

    def test_clipped_and_small(self):
        self.rgb[:] = 105
        self.assertFalse(continuous_stone(self.rgb,[.5,.95,.2,.1]))
        self.assertFalse(continuous_stone(self.rgb,[.5,.5,.02,.02]))

    def test_wall(self):
        path = Path(__file__).resolve().parents[1]/'figures/u1/wall.png'
        with Image.open(path) as image:
            self.assertTrue(continuous_stone(np.array(image.convert('RGB')),[.105,.224,.21,.447]))

    def test_backup_only_on_empty(self):
        self.guard.secondary = Mock()
        self.guard.secondary.candidates.return_value = [self.box,self.box]
        self.guard.candidates(self.rgb,.30)
        self.guard.secondary.candidates.assert_not_called()
        self.raw.candidates.return_value = []
        self.assertEqual(self.guard.candidates(self.rgb,.30),[self.box])

    def test_review(self):
        data = labels()
        self.assertEqual(len(data),24)
        self.assertEqual(sum(map(len,data.values())),22)
        self.assertFalse(data['wood_6241_0001_000.png'])

    def test_flag(self):
        with self.assertRaisesRegex(ValueError,'prey_recall'):
            build_unified(prey_surface=True)
