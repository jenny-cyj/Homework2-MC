import unittest
from unittest.mock import patch
import numpy as np
from mc_rl.coal_natural import natural_hint,eligible

class NaturalTest(unittest.TestCase):
    def test_image_contract(self):
        for a in [np.zeros((512,512,3)),np.zeros((64,64,3),np.uint8)]:
            with self.assertRaises(ValueError):
                natural_hint(a)

    def test_uniform(self):
        self.assertIsNone(natural_hint(np.full((512,512,3),76,np.uint8)))

    def test_contrast(self):
        v=dict(n=7,fill=.09,biggest=.36,score=.4,ratio=.45,gap=.03,bright=.04,odd=.47)
        self.assertTrue(eligible(v))
        for key,val in dict(biggest=.9,score=.81,ratio=.7,gap=.23,odd=0).items():
            self.assertFalse(eligible(dict(v,**{key:val})))

    def test_local_fallback(self):
        with patch('mc_rl.coal_natural.features',return_value=None),patch('mc_rl.coal_natural.local_points',return_value=(33,188)):
            self.assertEqual(natural_hint(np.zeros((512,512,3),np.uint8)),dict(point=(33,188),support=None))
