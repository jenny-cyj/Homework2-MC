"""Do not infer outcomes from unmatched frames or truncated windows."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.shore_results import bank_spins, check_prefix, follow, intervention, pitched, signal


def row(t, **changes):
    fields = dict(ticks=t, end=t+8, stage='hunt', phase='collect', target='null',
                  x=0, z=0, end_x=0, end_z=0, pitch=30, action='forward',
                  other='forward', other_phase='collect', shore={}, life=20, end_hp=20,
                  air=300, end_air=300, meat=0, end_meat=0, water=0, path_water=0)
    fields.update(changes)
    return fields


class ShoreResultTests(unittest.TestCase):
    def test_first_divergence_is_independent_of_active_policy(self):
        old = row(8, other='turn_left_big', other_phase='bank', water=1, path_water=1)
        new = row(8, action='turn_left_big', phase='bank', shore={'source':'pursuit'},
                  water=1, path_water=1)
        for version, case in [('before', old), ('after', new)]:
            self.assertTrue(pitched(case))
            self.assertTrue(intervention(case))
            self.assertEqual(check_prefix([row(0), case, row(16, other='', other_phase='')],
                                           dict(active=version, first=8)), 8)

    def test_no_shadow_after_action_changes(self):
        alt = row(0, water=1, path_water=1, other='turn_right_big')
        with self.assertRaises(ValueError):
            check_prefix([alt, row(8)], dict(active='before', first=0))

    def test_horizon_is_not_a_pitched_intervention(self):
        for case in [row(0, pitch=12, water=1, path_water=1), row(0, water=1),
                     row(0, path_water=1), row(0, phase='bank', action='turn_left_big',
                                               shore={'source':'level'})]:
            self.assertFalse(intervention(case))

    def test_window_stops_on_retirement(self):
        seq = [row(0), row(8, end_x=1), row(16, stage='site', end_x=4, end_hp=12)]
        result = follow(seq, 0)
        self.assertEqual(result['follow'],16)
        self.assertEqual(result['away'],'')
        self.assertEqual(result['loss'],0)

    def test_count_applied_motion_and_actual_lock_only(self):
        seq = [row(0, phase='bank', target='[1]'), row(8, end_z=-2, end_hp=18),
               row(16, life=18, end_hp=18, phase='track', target='[1]', end_meat=1)]
        result = follow(seq, 0)
        self.assertEqual(result['seen_again'],16)
        self.assertEqual(result['away'],16)
        self.assertEqual(result['loss'],2)
        self.assertEqual(result['meat'],1)

    def test_ignore_events_after_eighty_ticks(self):
        result = follow([row(t) for t in range(0,80,8)] + [row(80,end_x=5)],0)
        self.assertEqual(result['follow'],80)
        self.assertEqual(result['away'],'')

    def test_setup_actions_are_not_shadow_advice(self):
        start = row(0, stage='setup', other='', other_phase='')
        plan = dict(active='after', first=None, handoff=8)
        self.assertIsNone(check_prefix([start, row(8)], plan))
        with self.assertRaises(ValueError):
            check_prefix([start, row(8, stage='setup', other='')], plan)

    def test_level_turn_comparison_is_separate(self):
        case = row(8, action='turn_right_big', other='turn_left_big',
                   phase='bank', pitch=0, water=1, path_water=1)
        self.assertEqual(check_prefix([case],dict(active='guard',first=8)),8)
        with self.assertRaises(ValueError):
            check_prefix([case],dict(active='before',first=8))

    def test_footpath_water_alone_is_visible_before_jump(self):
        with TemporaryDirectory() as out:
            frame = Path(out)/'footpath.png'
            picture = Image.new('RGB', (512,512))
            picture.paste((0,0,255), (180,452,332,512))
            picture.save(frame)
            case = row(0, action='forward_jump', water=0, path_water=1)
            report = signal(frame, case)
            self.assertEqual(report['wide_pct'],0)
            self.assertGreater(report['bottom_pct'],13)
            self.assertFalse(intervention(case))
            with self.assertRaises(ValueError):
                signal(frame, row(0))

    def test_water_spin_allows_leveling_but_excludes_survey(self):
        seq = [row(t, action='turn_left_big', phase='bank', water=1) for t in range(0,56,8)]
        seq[1].update(action='look_level', phase='level')
        self.assertEqual(bank_spins(seq),1)
        seq[4]['phase'] = 'survey'
        self.assertEqual(bank_spins(seq),0)

    def test_water_spin_requires_same_direction_and_local_motion(self):
        seq = [row(t, action='turn_right_big', phase='bank', water=1) for t in range(0,48,8)]
        self.assertEqual(bank_spins(seq),1)
        seq[-1]['end_x'] = 2
        self.assertEqual(bank_spins(seq),0)
        seq[-1].update(end_x=0, action='turn_left_big')
        self.assertEqual(bank_spins(seq),0)
