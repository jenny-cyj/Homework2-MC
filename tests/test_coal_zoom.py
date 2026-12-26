import unittest
from unittest.mock import patch

import numpy as np

from mc_rl import coal_zoom as zoom


class CoalZoomTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((512, 512, 3), np.uint8)

    def test_no_new_search_or_replacement(self):
        for source, payload in [('none', None), ('raw', [('coal_ore', (1, 2, 3, 4), .91)])]:
            obs = source, payload
            with patch.object(zoom, 'observe_with_far', return_value=obs), \
                    patch.object(zoom, 'detect_filtered') as detect:
                primary, extra = zoom.observe_with_zoom(self.rgb)
                self.assertIs(primary, obs)
                self.assertEqual(extra, ())
                detect.assert_not_called()

    def test_point_and_mapped_box(self):
        self.rgb[11, 10] = 125
        before = self.rgb.copy()
        with patch.object(zoom, 'detect_filtered', return_value=[
                ('coal_ore', (100, 100, 180, 180), 1.2),
                ('coal_ore', (18, 19, 27, 30), .85)]) as detect:
            for source in ('far', 'natural'):
                result, = zoom.review_hint(self.rgb, source, {'point': [10, 11]})
                self.assertEqual(result, (source, (10, 11), (9, 9, 14, 15), .85, 2))
            self.assertEqual(detect.call_count, 2)
            np.testing.assert_equal(detect.call_args[0][0][22, 20], [125]*3)
        np.testing.assert_equal(before, self.rgb)

    def test_odd_scale_padding_and_boundary(self):
        for src in ('edge', 'partial', 'small'):
            with patch.object(zoom, 'detect_filtered',
                              side_effect=[[], [('coal_ore', (500, 501, 512, 512), 1.03)]]) as detect:
                item, = zoom.review_hint(self.rgb, src, {'box': [510.5, 510, 512, 512]})
                self.assertEqual(item.box, (508, 509, 512, 512))
                self.assertEqual(item.scale, 3)
                self.assertEqual(detect.call_args[0][0].shape, self.rgb.shape)

    def test_distant_box_is_not_a_confirmation(self):
        with patch.object(zoom, 'detect_filtered',
                          return_value=[('coal_ore', (1, 20, 255, 255), .9)]) as detect:
            self.assertFalse(zoom.review_hint(self.rgb, 'far', {'point': [300, 300]}))
            self.assertEqual(detect.call_count, 3)

    def test_last_scale_and_original_hint(self):
        obs = ('partial', {'box': [100, 190, 120, 210]})
        with patch.object(zoom, 'observe_with_far', return_value=obs), \
                patch.object(zoom, 'detect_filtered',
                             side_effect=[[], [], [('coal_ore', (247, 247, 261, 261), 1.)]]):
            primary, (item,) = zoom.observe_with_zoom(self.rgb)
            self.assertIs(primary, obs)
            self.assertEqual(item, ('partial', (110, 200), (107, 197, 112, 202), 1., 4))

    def test_original_crack_rejection(self):
        with patch.object(zoom, '_overlay', return_value=True) as overlay, \
                patch.object(zoom, 'detect_filtered') as detect:
            self.assertEqual(zoom.review_hint(self.rgb, 'far', {'point': [5, 7]}), ())
            overlay.assert_called_once_with(self.rgb, 5, 7, 32)
            detect.assert_not_called()

    def test_central_crack_veto_is_local(self):
        self.rgb[:] = 125
        self.rgb[235:251, 235:251] = 48
        with patch.object(zoom, 'detect_filtered', return_value=[]) as detect:
            self.assertFalse(zoom.review_hint(self.rgb, 'far', {'point': [260, 251]}))
            detect.assert_not_called()
            zoom.review_hint(self.rgb, 'far', {'point': [180, 251]})
            self.assertEqual(detect.call_count, 3)

    def test_input_contract(self):
        for src, hint in [('far', None), ('far', {'point': [1, np.nan]}),
                          ('natural', {'point': [512, 1]}), ('unknown', {}),
                          ('partial', {'box': [1, 3, 1, 8]})]:
            with self.assertRaises(ValueError):
                zoom.review_hint(self.rgb, src, hint)
        for image in (self.rgb[1:], self.rgb.astype(float), self.rgb[:, :, 0], None):
            with self.assertRaises(ValueError):
                zoom.review_hint(image, 'none', None)


if __name__ == '__main__':
    unittest.main()
