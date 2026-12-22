import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.prey_background import BackgroundGuard, background_reason


class BackgroundTests(unittest.TestCase):
    def test_white_wool_requires_sky_to_be_rejected(self):
        image = np.full((128,128,3),255,np.uint8)
        box = [.5,.5,1.,1.,.77]
        self.assertIsNone(background_reason(image,box))
        image[:40] = (161,193,240)
        self.assertEqual(background_reason(image,box),'sun')

    def test_rejection_keeps_original_coordinates_and_threshold(self):
        image = np.full((128,128,3),[80,80,80],np.uint8)
        image[:,:64] = (231,189,32)
        good = [.75,.5,.5,.5,.21]
        bad = [.25,.5,.5,.5,.84]
        source = Mock()
        source.candidates.return_value = [bad,good]
        self.assertEqual(BackgroundGuard(source).candidates(image,.16),[good])
        source.candidates.assert_called_once_with(image,.16)

    def test_two_shade_cap_and_plain_brown_region(self):
        image = np.full((128,128,3),[113,85,66],np.uint8)
        box = [.5,.5,.5,.5,.6]
        self.assertIsNone(background_reason(image,box))
        image[:64] = (202,151,119)
        self.assertEqual(background_reason(image,box),'brown_mushroom')
        self.assertIsNone(background_reason(image,[.5,.5,0.,0.,.9]))
