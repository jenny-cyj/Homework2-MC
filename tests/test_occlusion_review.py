import unittest
from unittest.mock import patch

import numpy as np

from mc_rl.occlusion_review import likely_overlay, oak_proposals, review_coal
from mc_rl.visual_recheck import describe


class TestReview(unittest.TestCase):
    def setUp(self):
        self.im = np.full((512, 512, 3), 100, np.uint8)
        self.box = (240, 240, 272, 272)
        self.raw = [('coal_ore', self.box, 1.0)]
        self.a = describe(0, 'coal', self.im, self.box, 0, 0)

    def test_oak_and_dirt(self):
        for x in range(220, 270):
            self.im[100:126, x] = (80, 63, 39) if x % 4 < 2 else (40, 32, 20)
        self.assertEqual(oak_proposals(self.im), [(220, 100, 270, 126)])
        self.im[100:126, 220:270] = (98, 69, 47)
        self.assertFalse(oak_proposals(self.im))

    def test_flat_and_horizontal(self):
        self.im[100:125, 100:180] = (80, 63, 39)
        self.assertFalse(oak_proposals(self.im))
        self.im[100:125:2, 100:180] = (40, 32, 20)
        self.assertFalse(oak_proposals(self.im))

    def test_validate(self):
        with self.assertRaises(ValueError):
            oak_proposals(self.im.astype(float))
        with self.assertRaises(ValueError):
            review_coal(self.im[1:], 1, 0, 0)

    def test_new_damage_vs_existing_flecks(self):
        before = self.im.copy()
        self.im[250:260, 244:266] = 38
        self.assertTrue(likely_overlay(self.im, before, self.box))
        self.assertFalse(likely_overlay(self.im, self.im, self.box))
        with patch('mc_rl.occlusion_review.detect_filtered', return_value=self.raw):
            result = review_coal(self.im, 8, 0, 0, before=before, attacking=True)
            self.assertEqual(result.source, 'attack_change')
            self.assertFalse(result.detections)
            self.assertTrue(review_coal(self.im, 8, 0, 0, before=before).detections)
            self.assertTrue(review_coal(self.im, 8, 0, 0, attacking=True).detections)

    def test_off_centre_damage_does_not_hide_distant_coal(self):
        before = self.im.copy()
        self.im[30:40, 30:50] = 30
        self.assertFalse(likely_overlay(self.im, before, (25, 25, 55, 55)))

    def test_missing_and_expired(self):
        with patch('mc_rl.occlusion_review.observe') as probe:
            for t, stationary in [(0, True), (1, False), (33, True)]:
                out = review_coal(self.im, t, 0, 0, stationary=stationary, anchor=self.a)
                self.assertFalse(out.detections)
            probe.assert_not_called()

    def test_zoom_needs_current_evidence(self):
        with patch('mc_rl.occlusion_review.observe', return_value=('natural', {'point': (256, 256)})):
            def read():
                return review_coal(self.im, 10, 0, 0, stationary=True, anchor=self.a)
            self.assertFalse(read().detections)
            with patch('mc_rl.occlusion_review.detect_filtered', return_value=self.raw):
                result = read()
                self.assertEqual(result.source, 'zoom')
                self.assertEqual(result.detections[0][1], (248, 248, 264, 264))
                self.assertIsNone(result.anchor)
                self.im[:] = 170
                self.assertFalse(read().detections)

    def test_reject_unrelated_zoom(self):
        with patch('mc_rl.occlusion_review.observe', return_value=('natural', {'point': (256, 256)})), \
                patch('mc_rl.occlusion_review.detect_filtered', return_value=[('coal_ore', (0, 0, 32, 32), 1.)]):
            result = review_coal(self.im, 10, 0, 0, stationary=True, anchor=self.a)
            self.assertFalse(result.detections)


    def test_camera_and_action_boundaries(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from PIL import Image
        from scripts.occlusion_audit import replay

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = [dict(t=t, x=int(t >= 2), y=0, z=0, yaw=int(t >= 5), pitch=0,
                         keys=["attack"] if t >= 3 else []) for t in range(6)]
            (folder / "trace.json").write_text(json.dumps(dict(rows=rows)))
            for t in (0, 2, 3, 4, 5):
                Image.fromarray(self.im).save(folder / f"{t}.png")
            with patch("scripts.occlusion_audit.review_coal") as call:
                call.return_value.anchor = self.a
                self.assertEqual(len(list(replay(folder))), 5)
                calls = [c.kwargs for c in call.call_args_list]
                self.assertFalse(calls[1]['stationary'])
                self.assertFalse(calls[2]['attacking'])
                self.assertTrue(calls[3]['attacking'])
                self.assertIsNotNone(calls[3]['before'])
                self.assertIsNone(calls[4]['before'])
