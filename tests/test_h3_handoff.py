import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.h3_handoff import PUBLIC, candidates, guide, public, ready
from scripts.report_handoff import summarize
from mc_rl.macros import MACRO_INDEX


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.s = dict(hand='wooden_sword',air=300,life=20,meat=0,pitch=0,yaw=0)
        self.animal = dict(dx=0,dy=0,dz=4,name='Pig')
        self.options = candidates(self.s,dict(entities=[self.animal]))

    def test_whitelist(self):
        raw = {k:object() for k in PUBLIC}
        obs = public(dict(raw,priv_grid=1,priv_entities=2,priv_ray=3,privileged=4,other=5))
        self.assertEqual(set(obs),{'pov','location_stats','inventory','life_stats','equipped_items'})

    def test_gate(self):
        self.assertEqual(ready(self.s,self.options)['kind'],'Pig')
        for changed in [dict(hand='air'),dict(meat=1),dict(air=288),dict(life=10)]:
            self.assertIsNone(ready(dict(self.s,**changed),self.options))
        for update in [dict(name='beef'),dict(dz=-4),dict(dz=7),dict(dz=1),dict(dy=3)]:
            opts=candidates(self.s,dict(entities=[dict(self.animal,**update)]))
            self.assertIsNone(ready(self.s,opts))

    def test_no_teacher_swing(self):
        for name in ('attack','chop'):
            env = SimpleNamespace(state=self.s,expert_action=Mock(return_value=MACRO_INDEX[name]))
            self.assertIn(guide(env),('back','forward_jump'))

    def test_no_contact_is_separate_from_failure(self):
        plan=dict(search=1200,limit=600)
        d=dict(seed=1,search=1200,teacher=[],contact=None,stop='no_contact',
               seconds=1,setup_seconds=1)
        skipped=summarize(d,plan)
        self.assertIsNone(skipped['meat'])
        row=dict(t=0,planned=8,hand='wooden_sword',meat=0,strike=False,target=None,hazard='water')
        failed=summarize(dict(d,contact=self.options[0],rows=[row],elapsed=1,
                              attacks=[],stop='no_safe_path',meat=0),plan)
        self.assertEqual(failed['meat'],0)
        self.assertEqual(failed['hazards'],1)
