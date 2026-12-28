"""Natural-trial accounting checks without Minecraft or model weights."""
import unittest
from copy import deepcopy

from scripts.terrain_s2_natural import motion, pair, timings
from scripts.terrain_s2_recheck import outcome


def track(n=33):
    return [dict(t=t, x=t/8, z=0., y=64., yaw=0., pitch=0., life=20., air=300.,
                 nav=dict(mode='land'), keys=['forward'], camera=[0., 0.]) for t in range(n)]


class NaturalComparisonTests(unittest.TestCase):
    def test_compare_checks_last_observation_and_never_counts_it_as_action(self):
        a = dict(timeline=track())
        b = deepcopy(a)
        b['timeline'][5]['camera'][0] = 1.
        b['timeline'][8]['keys'] = []
        b['timeline'][-1]['life'] = 18.
        self.assertEqual(pair(a, b), dict(changed_ticks=2, first_action_change=5,
                                         first_pose_or_hp_change=32))
        self.assertIsNone(pair(a, a)['first_action_change'])

    def test_stalls_only_count_consecutive_attempts(self):
        frames = track(28)
        for row in frames:
            row['x'] = 0.
        self.assertEqual(motion(frames), dict(moving_ticks=27, stuck_events=1))
        frames[9]['keys'] = []
        self.assertEqual(motion(frames), dict(moving_ticks=26, stuck_events=2))
        self.assertEqual(motion(frames[:8])['stuck_events'], 0)

    def test_latency_and_verdict_counts_exclude_reuse(self):
        sample = dict(status='call', verdict='pass', ms=108., depth_ms=100., conflict=True)
        rows = [sample, dict(status='reuse', verdict='pass', ms=8.),
                dict(status=None, verdict=None, ms=10.)]
        summary = timings(rows)
        self.assertEqual(summary['checks'], 1)
        self.assertEqual(summary['pass'], 1)
        self.assertEqual(summary['reuse'], 1)
        self.assertEqual(summary['conflicts'], 1)
        self.assertEqual(summary['check_mean_ms'], 100.)
        self.assertEqual(summary['mean_ms'], 42.)
        self.assertIsNone(timings(rows[1:])['check_mean_ms'])

    def test_late_damage_and_incomplete_outcomes(self):
        frames = track()
        self.assertEqual(outcome(frames, 0)['outcome'], 'traversed')
        self.assertEqual(outcome(frames, 1)['outcome'], 'unscored')
        frames[32]['life'] = 18.
        self.assertEqual(outcome(frames, 0)['damage'], '32')
        self.assertEqual(outcome(frames, 0)['outcome'], 'damage_ahead')

    def test_water_vertical_fall_and_standing_do_not_imply_clearance(self):
        for t, key, val in ((20, 'air', 280.), (5, 'y', 61.), (8, 'x', .1)):
            frames = track()
            frames[t][key] = val
            self.assertEqual(outcome(frames, 0)['outcome'], 'unscored')


if __name__ == '__main__':
    unittest.main()
