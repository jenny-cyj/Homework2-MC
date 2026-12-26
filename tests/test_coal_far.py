import unittest
import numpy as np
from mc_rl.coal_far import far_hint

class FarTest(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((512,512,3),72,np.uint8)
        for i,y in enumerate((213,217,221)):
            for j,x in enumerate((175,179,183)):
                self.rgb[y,x]=33+(i+j)%2

    def test_contract(self):
        for a in [self.rgb[:256],self.rgb.astype(float)]:
            with self.assertRaises(ValueError):
                far_hint(a)

    def test_uniform(self):
        self.assertIsNone(far_hint(np.full_like(self.rgb,72)))

    def test_small_marks(self):
        r=far_hint(self.rgb)
        self.assertIsNotNone(r)
        self.assertEqual(r['clusters'],9)
        self.assertTrue(all(abs(a-b)<=3 for a,b in zip(r['point'],(179,217))))

    def test_bright_rock(self):
        self.assertIsNone(far_hint(self.rgb+40))

    def test_non_neutral(self):
        self.rgb[:,:,0]+=18
        self.assertIsNone(far_hint(self.rgb))
