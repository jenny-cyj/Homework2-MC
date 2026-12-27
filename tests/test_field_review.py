import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.field_review import Proposal, field_prey, prey_proposals, review_prey
from mc_rl.wool_review import pale_compact, wool_overlap
from scripts.field_review_audit import metrics


class FieldTest(unittest.TestCase):
    def setUp(self):
        self.im = np.full((512, 512, 3), (54, 95, 46), np.uint8)
        self.box = (.5, .5, .06, .06, .67)

    def test_mapping_and_no_mutation(self):
        detector, verifier = Mock(), Mock()
        verifier.score.return_value = .8
        detector.candidates.side_effect = [[], [], [], [], [[.75, .5, .1, .2, .73]]]
        original = self.im.copy()
        p, = field_prey(self.im, detector, verifier)
        self.assertEqual(p.source, 'right')
        self.assertEqual(p.box, (.875, .5, .05, .10, .73))
        np.testing.assert_equal(self.im, original)
        self.assertIs(verifier.score.call_args[0][0], self.im)

    def test_new_views_optional_and_no_memory(self):
        detector = Mock()
        detector.candidates.return_value = []
        self.assertEqual(prey_proposals(self.im, detector, None, extra=False), ())
        self.assertEqual(detector.candidates.call_count, 2)
        self.assertEqual(field_prey(self.im, detector, None), ())

    def test_coat_support_keeps_low_original_score(self):
        self.im[240:272, 240:272] = (33, 26, 19)
        self.im[249:257, 244:251] = 100
        p = Proposal('detail', (*self.box[:4], .075), .67, False)
        self.assertFalse(review_prey(self.im, [p], baseline=True)[0].keep)
        d, = review_prey(self.im, [p])
        self.assertTrue(d.keep)
        self.assertEqual(d.proposal.box[-1], .075)
        self.assertFalse(review_prey(self.im, [p._replace(wolf=True)])[0].keep)
        self.assertFalse(review_prey(self.im, [p._replace(verification=.34)])[0].keep)

    def test_mushroom_and_giant_stem(self):
        p = Proposal('center', self.box, .43, False)
        self.im[241:256, 241:271] = (145, 109, 85)
        self.im[256:268, 241:271] = (114, 86, 67)
        self.assertTrue(review_prey(self.im, [p], baseline=True)[0].keep)
        self.assertEqual(review_prey(self.im, [p])[0].reason, 'mushroom')
        self.im[240:272, 240:272] = (175, 172, 164)
        self.assertFalse(review_prey(self.im, [p])[0].keep)
        self.im[240:272, 240:272] = (196, 132, 133)
        self.assertTrue(review_prey(self.im, [p])[0].keep)

    def test_reject_stone_not_dark_wool(self):
        p = Proposal('full', self.box, .72, False)
        self.im[240:272, 240:272] = np.arange(70, 102, dtype=np.uint8)[None, :, None]
        self.assertEqual(review_prey(self.im, [p])[0].reason, 'stone')
        self.im[240:272, 240:272] = 22
        self.assertTrue(review_prey(self.im, [p])[0].keep)

    def test_base_priority_and_nms(self):
        p = Proposal('center', self.box, .7, False)
        a = Proposal('detail', (*self.box[:4], .97), .81, False)
        b = Proposal('left', (.21, .5, .08, .08, .82), .73, False)
        results = review_prey(self.im, [a, b, p])
        self.assertEqual([d.proposal for d in results if d.keep], [p, b])
        self.assertEqual(results[1].reason, 'duplicate')

    def test_sheep_only_local_and_pale_reference(self):
        animal = (.5, .5, .08, .14, .87)
        sheep = (.5, .5, .055, .13, .24)
        birch = (.22, .49, .06, .13, .26)
        self.im[:] = 165
        self.assertFalse(pale_compact(self.im, sheep))
        self.assertTrue(pale_compact(self.im, self.box))
        self.assertTrue(wool_overlap(self.im, sheep, [animal]))
        self.assertFalse(wool_overlap(self.im, sheep, []))
        self.assertFalse(wool_overlap(self.im, birch, [animal]))
        self.im[:, 240:253] = (172, 172, 168)
        self.assertFalse(wool_overlap(self.im, sheep, [animal]))

    def test_unknown_regions_and_top_one(self):
        r = dict(box=[240, 240, 272, 272], negative_regions=[[0, 0, 85, 85]])
        a = (.1, .1, .08, .12, .76)
        b = (.81, .18, .06, .14, .95)
        result = metrics(r, [b, a, a, self.box, self.box])
        self.assertEqual(result['detected_targets'], 1)
        self.assertEqual(result['top1_correct'], 0)
        self.assertEqual(result['false_positive_boxes'], 2)
        self.assertEqual(result['false_positive_frames'], 1)
        self.assertEqual(metrics(dict(r, box=None), [b])['annotated_targets'], 0)

    def test_contract(self):
        for im in (self.im[1:], self.im[:, :, 1], self.im.astype(float), None):
            with self.assertRaises(ValueError):
                field_prey(im, None, None)


if __name__ == '__main__':
    unittest.main()
