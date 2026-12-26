import unittest
from collections import Counter, defaultdict

from scripts.coal_distant_audit import accumulate, counts


class DistantAuditTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(split='new', scene='bank', raw=[], point=None, zoom=[],
                        hints=[((20, 20), .9), ((30, 30), .8)], reviews=[None, None])
        self.gt = (10, 10, 30, 30)

    def test_review_needs_both_point_and_center(self):
        self.row['reviews'] = [(self.row['hints'][0], (20, 20, 40, 40), 1., 1.),
                               (self.row['hints'][1], (10, 10, 32, 32), 1., 1.)]
        values = counts(self.row, self.gt)
        self.assertTrue(values['top1'])
        self.assertTrue(values['reviewed'])
        self.assertFalse(values['newcheck'])

    def test_no_duplicate_credit(self):
        self.row.update(point=(10, 10), raw=[('coal_ore', (5, 5, 25, 25), .99)])
        self.row['reviews'][0] = (self.row['hints'][0], (10, 10, 30, 30), .99, 3.5)
        result = counts(self.row, self.gt)
        self.assertTrue(result['union_check'])
        self.assertFalse(result['extra'])
        self.assertFalse(result['extra_check'])
        self.assertFalse(result['clean'])

    def test_background_vs_target_views(self):
        groups = defaultdict(Counter)
        accumulate(groups, dict(self.row, gt=[('stone', None)]))
        self.assertEqual(groups['new_neg']['alerts'], 1)
        self.assertFalse(groups['new_neg']['top2'])
        accumulate(groups, dict(self.row, split='pilot',
                                gt=[('wall', self.gt), ('near', self.gt), ('ice', (0, 0, 5, 5))]))
        self.assertEqual(groups['pilot_pos']['n'], 2)
        self.assertEqual(groups['pilot_pos']['extra'], 1)


if __name__ == '__main__':
    unittest.main()
