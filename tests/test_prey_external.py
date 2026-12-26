import unittest
import numpy as np

from mc_rl.prey_pig import supplemental_boxes, pig_boxes
from scripts.pig_external import fit


class ExternalPigTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((512,512,3),np.uint8)
        self.table = np.zeros((32,32,32),np.uint8)

    def paint(self, colours, size):
        self.rgb[100:100+size,100:100+size] = np.asarray(colours*int(size/2))
        for r,g,b in colours:
            self.table[r//8,g//8,b//8] = 1

    def test_tiny_needs_nearby_anchor(self):
        self.paint([(104,56,56),(136,88,88)],8)
        def detect(x):
            return list(supplemental_boxes(self.rgb,self.table,[(x/512,104/512)]))
        self.assertFalse(detect(300))
        self.assertEqual(len(detect(120)),1)

    def test_night_and_legacy(self):
        self.paint([(48,24,40),(80,48,72)],18)
        base = np.zeros(2048,np.uint8)
        self.assertFalse(pig_boxes(self.rgb,base))
        self.assertEqual(len(pig_boxes(self.rgb,np.r_[base,self.table.ravel()])),1)

    def test_exclude_evaluation_groups(self):
        rows = [(group,'x',self.rgb,[]) for group in ('screens','night_check')]
        base = np.ones(2048,np.uint8)
        table = fit(rows,base)
        np.testing.assert_array_equal(table[:2048],base)
        self.assertFalse(table[2048:].any())
