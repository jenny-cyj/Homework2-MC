import unittest

from mc_rl.target_metrics import TargetMetrics


class MotionTests(unittest.TestCase):
    def test_stall_excludes_idle_and_resets_after_recovery(self):
        metrics = TargetMetrics()
        before = dict(x=0., z=0., air=300.)
        for _ in range(24):
            metrics.step(before, before, {})
        self.assertEqual(metrics.summary()['stuck_events'], 0)
        for _ in range(16):
            metrics.step(before, before, dict(forward=1))
        self.assertEqual(metrics.summary()['stuck_events'], 1)
        self.assertEqual(metrics.summary()['max_stuck_ticks'], 16)
        after = dict(before, z=.3)
        metrics.step(before, after, dict(forward=1))
        for _ in range(8):
            metrics.step(after, after, dict(forward=1))
        self.assertEqual(metrics.summary()['stuck_events'], 2)
        metrics.step(after, after, {})
        for _ in range(8):
            metrics.step(after, after, dict(left=1))
        self.assertEqual(metrics.summary()['stuck_events'], 3)
        self.assertEqual(metrics.summary()['side_ticks'], 8)

    def test_slow_valid_movement_is_not_stall(self):
        metrics = TargetMetrics()
        for i in range(50):
            metrics.step(dict(x=0, z=i*.04), dict(x=0, z=(i+1)*.04, air=300),
                         dict(forward=1))
        self.assertEqual(metrics.summary()['stuck_events'], 0)
