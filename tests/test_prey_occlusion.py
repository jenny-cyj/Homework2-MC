import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.field_review import Proposal, review_prey
from mc_rl.prey_occlusion import observe_occlusion, review_occlusion


class TestPreyOcclusion(unittest.TestCase):
    def setUp(self):
        self.im = np.full((512, 512, 3), (63, 84, 64), np.uint8)
        self.p = Proposal('full', (.5, .5, .0625, .0625, .83), .73, False)
        self.patch = self.im[240:272, 240:272]

    def test_rock_against_sky_does_not_change_old_review(self):
        self.patch[:6] = (174, 201, 252)
        self.patch[6:] = 93
        self.assertTrue(review_prey(self.im, [self.p])[0].keep)
        self.assertEqual(review_occlusion(self.im, [self.p]), ((), (self.p,), ()))
        self.assertTrue(review_prey(self.im, [self.p])[0].keep)

    def test_bright_rock_requires_grass_and_no_leg_evidence(self):
        self.patch[:] = 123
        self.assertEqual(review_occlusion(self.im, [self.p]).primary, (self.p,))
        self.patch[12:] = (63, 84, 64)
        self.assertEqual(review_occlusion(self.im, [self.p]).terrain, (self.p,))
        self.patch[12:20, 8:24] = (78, 65, 55)
        self.assertEqual(review_occlusion(self.im, [self.p]).primary, (self.p,))

    def test_snow_bank_and_animals(self):
        self.patch[:16] = (235, 252, 252)
        self.patch[16:] = (110, 78, 55)
        self.assertEqual(review_occlusion(self.im, [self.p]).terrain, (self.p,))
        for tone in ((120, 85, 84), (32, 32, 32)):
            self.patch[16:] = tone
            self.assertEqual(review_occlusion(self.im, [self.p]).primary, (self.p,))
        self.patch[16:] = (31, 24, 18)
        self.patch[18:24, 8:23] = 90
        self.assertEqual(review_occlusion(self.im, [self.p]).primary, (self.p,))

    def test_no_unmarked_coat_or_reversed_legs(self):
        self.patch[12:18, 5:24] = 140
        self.patch[13:15, 6:16] = 146
        self.assertFalse(review_occlusion(self.im, []).hints)
        self.patch[9:12, 8:18] = (78, 65, 55)
        self.assertFalse(review_occlusion(self.im, []).hints)

    def test_leg_fragments_are_separate_and_optional(self):
        for x in (2, 17):
            self.patch[10:14, x:x+9] = 140
            self.patch[12:14, x:x+9] = 155
            self.patch[14:18, x:x+7] = (78, 65, 55)
        copy = self.im.copy()
        detector = Mock()
        detector.candidates.return_value = []
        result = observe_occlusion(self.im, detector, None)
        self.assertEqual(detector.candidates.call_count, 5)
        self.assertEqual(result.primary, ())
        hint, = result.hints
        self.assertEqual(hint.pattern, 'wool_legs')
        self.assertEqual(len(hint.box), 4)
        self.assertGreater(hint.box[2]*512, 20)
        self.assertFalse(review_occlusion(self.im, [], fragments=False).hints)
        np.testing.assert_array_equal(self.im, copy)

    def test_cow_without_a_detection_and_duplicate_suppression(self):
        self.patch[3:19, 3:23] = (31, 24, 18)
        self.patch[3:10, 3:12] = (26, 21, 15)
        self.patch[11:16, 8:13] = 90
        hint, = review_occlusion(self.im, []).hints
        self.assertEqual(hint.pattern, 'brown_markings')
        self.assertEqual(review_occlusion(self.im, [self.p]), ((self.p,), (), ()))
        self.assertFalse(review_occlusion(np.zeros_like(self.im), []).hints)

    def test_three_pixel_slit_requires_nearby_foliage(self):
        self.patch[9:10, 5:11] = 140
        self.patch[10:12, 5:11] = (78, 65, 55)
        self.assertFalse(review_occlusion(self.im, ()).hints)
        self.patch[3:9, 5:11] = (21, 57, 17)
        hint, = review_occlusion(self.im, ()).hints
        self.assertEqual(hint.pattern, 'slit_wool')
        self.assertEqual(hint.box[3]*512, 5)

    def test_only_two_tan_legs_under_leaves(self):
        self.patch[4:11] = (21, 57, 17)
        self.patch[11:17, 7:12] = (88, 73, 61)
        self.assertFalse(review_occlusion(self.im, ()).hints)
        self.patch[11:17, 17:22] = (132, 110, 93)
        hint, = review_occlusion(self.im, ()).hints
        self.assertEqual(hint.pattern, 'paired_legs')
        self.assertEqual(hint.coat_pixels, 0)
        self.patch[4:11] = (110, 78, 55)
        self.assertFalse(review_occlusion(self.im, ()).hints)

    def test_strict_native_input(self):
        for im in (self.im[::2], self.im.astype(float)):
            with self.assertRaises(ValueError):
                review_occlusion(im, ())


if __name__ == '__main__':
    unittest.main()
