import unittest
from unittest.mock import patch

import numpy as np

from mc_rl.coal_vision import _candidate, detect_filtered
from mc_rl.trunk_review import trunk_cues, unsupported_canopy
from mc_rl.vein_review import VeinReview
from scripts.trunk_candidate_audit import consecutive
from scripts.vein_candidate_audit import local_peaks


class TrunkChecks(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((512, 512, 3), (11, 56, 14), np.uint8)

    def test_bark_and_branch(self):
        for y in range(110, 218, 6):
            self.rgb[y:y+4, 100:134] = (80, 62, 24)
        self.rgb[160:176, 220:300] = (80, 62, 24)
        before = self.rgb.copy()
        result = trunk_cues(self.rgb)
        self.assertEqual([v.kind for v in result], ['jungle'])
        self.assertEqual(result[0].box, (100, 110, 134, 216))
        np.testing.assert_array_equal(before, self.rgb)

    def test_needles_required_for_short_patch(self):
        self.rgb[200:211, 200:212] = (20, 12, 5)
        self.assertEqual(trunk_cues(self.rgb)[0].kind, 'spruce')
        self.rgb[170:200, 190:220] = (62, 62, 62)
        self.assertEqual(trunk_cues(self.rgb), [])

    def test_leaf_and_sky_flag(self):
        box = (0, 0, 200, 200)
        self.assertTrue(unsupported_canopy(self.rgb, box))
        self.rgb[:180] = (140, 165, 255)
        self.assertTrue(unsupported_canopy(self.rgb, box))
        self.rgb[10:190, 50:100] = (70, 50, 30)
        self.assertFalse(unsupported_canopy(self.rgb, box))

    def test_inputs(self):
        for bad in (self.rgb[1:], self.rgb.astype(float)):
            with self.assertRaises(ValueError):
                trunk_cues(bad)

    def test_stability_resets_on_gap_or_miss(self):
        self.assertEqual(consecutive([0, 4, 80, 84, 88], [1]*5), (0, 88, 3))
        self.assertEqual(consecutive([0, 4, 8, 12], [1, 0, 1, 1]), (0, None, 2))
        self.assertEqual(consecutive([], []), (None, None, 0))
        with self.assertRaises(ValueError):
            consecutive([8, 8], [1, 1])


class CoalChecks(unittest.TestCase):
    def setUp(self):
        self.ref = np.full((48, 48, 3), 96, np.uint8)
        for x, y in [(4, 4), (11, 21), (23, 3), (27, 29), (39, 14), (12, 36), (37, 39)]:
            self.ref[y:y+5, x:x+6] = 36
        self.rgb = np.full((512, 512, 3), 96, np.uint8)
        self.rgb[230:278, 220:268] = self.ref
        self.rgb[230:278, 268:316] = self.ref
        self.review = VeinReview(self.ref)

    def test_single_winner_unchanged(self):
        before = detect_filtered(self.rgb)
        raw = _candidate(self.rgb)
        peaks = local_peaks(self.rgb)
        selected = [p for p in peaks if p['selected']]
        self.assertEqual(len(selected), 1)
        p = selected[0]
        self.assertEqual((p['score'], *p['center'], p['side']), raw)
        self.assertTrue(all(q['reason'] == 'not_top1' for q in peaks if not q['selected']))
        self.assertEqual(detect_filtered(self.rgb), before)

    @patch('mc_rl.vein_review.detect_filtered', return_value=[])
    def test_no_primary_no_recheck(self, detector):
        self.assertEqual(self.review.candidates(self.rgb, attacking=True), [])
        detector.assert_not_called()
        self.assertEqual(self.review.candidates(self.rgb), [])
        detector.assert_called_once()

    @patch('mc_rl.vein_review.detect_filtered', return_value=[('coal_ore', (223, 225, 272, 282), 1.)])
    def test_neighbor_separation(self, _):
        faces = self.review.candidates(self.rgb)
        self.assertEqual({f.box for f in faces}, {(220, 230, 268, 278), (268, 230, 316, 278)})
        self.assertEqual(self.review.candidates(self.rgb, limit=1), faces[:1])

    def test_reject_flat_reference(self):
        with self.assertRaises(ValueError):
            VeinReview(np.zeros_like(self.ref))
