import unittest
from unittest.mock import patch

import numpy as np

from mc_rl import coal_distant as distant
from mc_rl.coal_vision import detect_filtered


class DistantCoalTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((512, 512, 3), 117, np.uint8)

    def test_faint_flecks_and_model_round_trip(self):
        # Exercise candidate extraction, the actual shipped weights and local
        # recheck. This artificial texture is a regression fixture only.
        rng = np.random.RandomState(5)
        self.rgb[65:97, 65:97] = rng.randint(110, 123, (32, 32, 1))
        x, y = rng.randint(74, 87, (2, 20))
        self.rgb[y, x] = rng.randint(68, 98, (len(x), 1))
        original = self.rgb.copy()
        raw = detect_filtered(self.rgb)
        hint, = distant.distant_hints(self.rgb)
        self.assertEqual(hint.point, (80, 80))
        self.assertGreater(hint.score, .8)
        result = distant.review_distant(self.rgb, hint)
        self.assertEqual(result.gain, 3.5)
        self.assertEqual(result.hint, hint)
        l, t, r, b = result.box
        self.assertTrue(l <= 80 < r and t <= 80 < b)
        np.testing.assert_array_equal(self.rgb, original)
        self.assertEqual(raw, detect_filtered(self.rgb))

    def test_empty_no_carry_over(self):
        for color in [0, 117, (32, 97, 150)]:
            self.rgb[:] = color
            self.assertEqual(distant.distant_hints(self.rgb), ())

    def test_threshold_distance_and_budget(self):
        points = np.array([(10, 23), (10, 10), (10, 24), (99, 99), (50, 60)])
        scores = np.array([.95, .96, .92, .699, .92])
        result = distant._select(self.rgb, points, scores)
        self.assertEqual(result, (((10, 10), .96), ((10, 24), .92)))
        self.assertFalse(distant._select(self.rgb, points[3:4], scores[3:4]))
        self.assertEqual(len(distant._select(self.rgb, points[:1], np.array([.7]))), 1)

    def test_native_crack_veto_at_both_stages(self):
        self.rgb[235:251, 235:251] = 48
        hint = distant.DistantHint((260, 251), .99)
        points = np.array([hint.point])
        self.assertFalse(distant._select(self.rgb, points, np.array([hint.score])))
        with patch.object(distant, '_candidate') as detect:
            self.assertIsNone(distant.review_distant(self.rgb, hint))
            detect.assert_not_called()

    def test_edge_and_unrelated_box(self):
        hint = distant.DistantHint((511, 510), .85)
        with patch.object(distant, '_from_candidate', side_effect=[
                [('coal_ore', (0, 0, 80, 120), 1.4)],
                [('coal_ore', (181, 182, 191, 192), .93)]]) as find:
            result = distant.review_distant(self.rgb, hint)
            self.assertEqual(result.box, (509, 509, 512, 512))
            self.assertEqual(find.call_count, 2)
            self.assertEqual(find.call_args[0][0].shape, (192, 192, 3))

    def test_native_first_and_no_unrelated_review(self):
        hint = distant.DistantHint((24, 24), .85)
        with patch.object(distant, '_from_candidate',
                          return_value=[('coal_ore', (90, 90, 103, 103), .98)]):
            self.assertEqual(distant.review_distant(self.rgb, hint).gain, 1.)
            other = distant.DistantHint((2, 2), .8)
            self.assertIsNone(distant.review_distant(self.rgb, other))

    def test_contract(self):
        for img in (None, self.rgb[1:], self.rgb[:, :, 0], self.rgb.astype(float)):
            with self.assertRaises(ValueError):
                distant.distant_hints(img)
        for point in [(512, 0), (0, -1), (1, np.nan)]:
            with self.assertRaises(ValueError):
                distant.review_distant(self.rgb, distant.DistantHint(point, .9))


if __name__ == '__main__':
    unittest.main()
