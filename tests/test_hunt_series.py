import unittest
from collections import Counter
from scripts.hunt_series import ARMS, SPECIES, key, schedule
from scripts.report_hunt_series import metrics, summarize


class HuntSeriesTests(unittest.TestCase):
    def test_balanced(self):
        cases=schedule()
        self.assertEqual(len({key(c) for c in cases}),72)
        for lane in SPECIES:
            for arm in ARMS:
                group=[c for c in cases if c['lane']==lane and c['version']==arm]
                self.assertEqual(Counter(c['position'] for c in group),{1:2,2:2,3:2})
        self.assertEqual(set(Counter(c['worker'] for c in cases).values()),{18})

    def result(self,win):
        case=schedule()[0]
        rows=[dict(t=0,macro='attack',phase='strike',planned=2,target=[1],events=[],meat=0),
              dict(t=2,macro='look_level',phase='route_scan',planned=8,target=None,
                   events=['released'],meat=0)]
        return case,dict(case,start=[.5,64.,.5,0.,0.,'wooden_sword'],elapsed=5,
                         rows=rows,min_life=20,warmup=10,phase='route_scan',
                         item='chicken',quantity=int(win),meat=int(win),passed=win)

    def test_cut_in_final_macro_and_timeout_cost(self):
        stats,marks=metrics(*self.result(False))
        self.assertEqual(stats['check_ticks'],3)
        self.assertEqual(stats['first_attack'],0)
        self.assertEqual(stats['first_interruption'],2)
        self.assertNotIn('肉入包',marks)
        group=summarize([stats,metrics(*self.result(True))[0]])[0]
        self.assertEqual(group['capped_mean'],202.5)
        self.assertEqual(group['success_median'],5)
        self.assertEqual(group['lost_after_scan'],1)

    def test_no_credit_wrong_animal(self):
        case,result=self.result(True)
        result['item']='porkchop'
        with self.assertRaises(ValueError):
            metrics(case,result)
