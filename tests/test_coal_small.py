import unittest
import numpy as np
from mc_rl.coal_small import small_hint

class SmallTest(unittest.TestCase):
    def test_input(self):
        for im in (np.zeros((64,64,3),np.uint8),np.zeros((512,512,3))):
            with self.assertRaises(ValueError):
                small_hint(im)

    def test_stone_and_flecks(self):
        im=np.full((512,512,3),100,np.uint8)
        self.assertIsNone(small_hint(im))
        for x in (195,200,205):
            for y in (195,200,205):
                im[y:y+2,x:x+2]=45
        self.assertEqual(small_hint(im)['box'],[195,195,207,207])
        im[201:203,203:205]=160
        self.assertIsNone(small_hint(im))

    def test_avoid_even_overlay(self):
        im=np.full((512,512,3),100,np.uint8)
        for x in (195,200,205):
            for y in (195,200,205):
                im[y:y+2,x:x+2]=44
        self.assertIsNone(small_hint(im))

    def test_partial_shade_and_foliage(self):
        im=np.full((512,512,3),86,np.uint8)
        for x in (195,200,205):
            for y in (195,200,205):
                im[y:y+2,x:x+2]=[36,38,44][(x-195)//5]
        self.assertIsNone(small_hint(im))
        self.assertIsNotNone(small_hint(im,partial=True))
        im[:,207:]=[90,140,220]
        self.assertIsNone(small_hint(im,partial=True))
        im[:,207:]=[38,95,29]
        self.assertIsNotNone(small_hint(im,partial=True))
