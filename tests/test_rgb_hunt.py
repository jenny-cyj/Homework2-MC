"""A warning, a veto, and abandoning the prey are separate observations."""
import unittest

from scripts.report_rgb_hunt import effects
from scripts.rgb_hunt import ARM, SPECIES, key, schedule


def step(t, risk=None, event=None, released=False):
    return dict(t=t,planned=2,phase='yield_path' if event=='yield' else 'close_in',
                nav=dict(risk=risk,event=event,proposed='forward'),
                hazard=risk if event else None,events=['released'] if released else [])


def measure(*rows):
    return effects(dict(rows=rows,elapsed=rows[-1]['t']+1,min_y=64.))


class RGBTrialTests(unittest.TestCase):
    def test_same_order_and_no_duplicate_names(self):
        trials = schedule()
        self.assertEqual(len(trials),24)
        self.assertEqual(len(set(map(key,trials))),24)
        for i in range(6):
            group = [c for c in trials if c['round']==i+1]
            self.assertEqual([c['lane'] for c in group],list(SPECIES))
            self.assertEqual({c['worker'] for c in group},set(range(4)))
            self.assertTrue(all(c['version']==ARM for c in group))

    def test_ordinary_expiry_and_warning_are_not_hazard_releases(self):
        stats = measure(step(0,'side_edge'),step(2,'ledge',released=True))
        self.assertEqual(stats['side_frames'],1)
        self.assertEqual(stats['ledge_frames'],1)
        self.assertFalse(stats['hazard_release'])
        self.assertEqual(stats['blocked_moves'],0)

    def test_repeated_veto_only_counts_one_trial_and_clips_hold(self):
        stats = measure(step(0,'water','yield'),step(2,'water','yield'))
        self.assertEqual(stats['hold_ticks'],3)
        self.assertEqual(stats['blocked_moves'],2)
        self.assertFalse(stats['water_release'])

    def test_edge_is_not_water(self):
        stats = measure(step(0,'ledge','yield'),step(2,'ledge','divert',True))
        self.assertTrue(stats['ledge_release'] and stats['hazard_release'])
        self.assertFalse(stats['water_release'] or stats['below_platform'])
