import unittest
from collections import Counter

from scripts.terrain_diagnosis import (
    CLASSES, LABELS, OUT, approach, cave_checks, path_label, read, rebound, select,
)


class TerrainDiagnosisTests(unittest.TestCase):
    def test_intervals_and_locations(self):
        states = [dict(ticks=t,x=x,z=0,pitch=0,stage='hunt',macro='forward',phase='explore')
                  for t,x in [(0,0),(8,1),(16,10),(400,2),(408,7),(800,12),(808,14),(816,20)]]
        self.assertEqual(select(states,{8,16,400,408,800,808}),
                         {8:'interval',408:'interval',808:'interval'})

    def test_reverse_requires_veto_and_heading(self):
        s,a,b,c = (dict(yaw=359),dict(phase='bank'),dict(yaw=1,phase='steer'),dict(phase='bank'))
        self.assertTrue(rebound(s,a,b,c))
        self.assertFalse(rebound(s,a,b,dict(phase='explore')))
        self.assertFalse(rebound(s,a,dict(yaw=3,phase='steer'),c))

    def test_reference_excludes_turns_and_future_views(self):
        seq = [dict(tick=i,action=a,yaw=y) for i,(a,y) in enumerate(
            [('forward',90),('turn_left',0),('forward_jump',359),('forward',0),('forward',0)])]
        self.assertEqual(approach(seq,seq[3]),seq[2:4])

    def test_unknown_is_not_safe(self):
        row = dict.fromkeys(CLASSES[:-1],'0')
        self.assertEqual(path_label(row),'1')
        row['drop']='?'
        self.assertEqual(path_label(row),'?')
        row['water']='1'
        self.assertEqual(path_label(row),'0')

    def test_actual_dark_descent_branch(self):
        logged = [(r['synthetic_case'],r['decision'],r['reason']) for r in cave_checks() if r['reason']]
        self.assertEqual(logged,[('dark_drop',5,'dark_descent'),('interrupted',10,'dark_descent')])

    def test_annotations(self):
        rows=read(LABELS)
        self.assertEqual(len({r['file'] for r in rows}),len(rows))
        for row in rows:
            self.assertTrue(all(row[k] in ('0','1','?') for k in CLASSES[:-1]))
            self.assertIn(row['water_side'], ('L','R','C','-','?'))
        self.assertEqual(Counter(r['sample'] for r in rows)['interval'],94)

    def test_local_results(self):
        if not (OUT/'fall_events.csv').exists():
            self.skipTest('Local replay results not installed')
        events=read(OUT/'fall_events.csv')
        self.assertEqual(len(events),9)
        self.assertEqual(sum(int(r['guard_any_stop']) for r in events),3)
        self.assertEqual(sum(int(r['candidate_in_approach']) for r in events),2)
        old=[r for r in read(OUT/'control.csv') if r['version']=='guard' and int(r['seed'])<=193512]
        self.assertEqual([sum(int(r[k]) for r in old) for k in ('bank','undo','reverse')],[61,48,41])
        for r in read(OUT/'metrics.csv'):
            self.assertEqual(sum(int(r[k]) for k in ('tp','fp','fn','tn','unknown')),int(r['n']))
