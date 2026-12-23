"""Keep loss events separate from rejected detections and scan turns."""
import unittest

from scripts.report_turn_hunt import tracking
from scripts.rgb_hunt import schedule


def step(t, yaw, x=None, events=(), phase='track'):
    return dict(t=t, yaw=yaw, y=64, phase=phase, planned=2, macro='noop',
                lock=1, target=None if x is None else [x,.5,.2,.2,.9], events=events)


class TurnReportTests(unittest.TestCase):
    def test_only_controller_differs_in_schedule(self):
        for version in ('T1','T2'):
            self.assertEqual(schedule(version),[dict(c,version=version) for c in schedule()])

    def test_wrap_and_ignore_scan(self):
        rows = [step(0,178,.8),step(2,-176,phase='survey'),step(4,-125)]
        stats = tracking(rows,[{} for r in rows],{})
        self.assertEqual(stats['peak_yaw'],3.)
        self.assertEqual(stats['fast_turns'],1)

    def test_reject_then_relock_is_not_an_expiry(self):
        rows = [step(0,0,.95),step(2,5,events=['reject_other'],phase='recover_target'),
                step(4,7,.51,['relocked','brake']),step(6,8,events=['brake'],phase='recover_target'),
                step(30,8,events=['search_expired'],phase='survey')]
        stats = tracking(rows,[{} for r in rows],{})
        self.assertEqual(stats['expiries'],1)
        self.assertEqual(stats['edge_expiries'],0)
        self.assertEqual(stats['rejected_at_loss'],0)
        self.assertEqual(stats['visible_brakes'],1)
        self.assertEqual(stats['lost_brakes'],1)

    def test_two_rejected_detections_one_loss(self):
        rows = [step(0,0,.9),step(2,2,events=['reject_other'],phase='recover_target'),
                step(4,3,events=['reject_other'],phase='recover_target'),
                step(26,8,events=['search_expired'],phase='survey')]
        stats = tracking(rows,[{} for r in rows],{})
        for metric in ('expiries','edge_expiries','rejected_at_loss','close_rejected'):
            self.assertEqual(stats[metric],1)
