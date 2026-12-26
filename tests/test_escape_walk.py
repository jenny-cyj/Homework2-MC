import json
import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mc_rl.escape_walk import EscapeWalk, opening
from scripts.escape_paths import witness
from scripts.escape_layouts import task_list, SPLITS, layout
from scripts.escape_trial import WalkScore
from scripts.train_escape import WalkBatch, Network


class Base:
    stage='explore'

    def __call__(self,obs,view):
        return dict(forward=1)


def frame(i,y=64):
    return dict(location_stats=dict(xpos=i,ypos=y,zpos=0,yaw=0,pitch=0),
                pov=np.zeros((512,512,3),np.uint8))


class TestWalk(unittest.TestCase):
    def test_no_takeover_on_flat(self):
        actor=EscapeWalk(Base())
        for i in range(72):
            actor(frame(i*.16),None)
        self.assertIsNone(actor.trigger)

    def test_shore_only_suppresses_passive_scan(self):
        water=np.zeros((512,512,3),np.uint8)
        water[320:,:,2]=180
        s=dict(x=0,y=64,z=0,air=300,life=20,pitch=0,yaw=0)
        for rev in [4,5]:
            actor=EscapeWalk(Base(),revision=rev)
            for t in range(0,33,4):
                actor.t=t
                actor._before(dict(s,yaw=t*7.5),water)
            if rev==4:
                self.assertEqual(actor.reason,'enclosed_scan')
            else:
                self.assertIsNone(actor.trigger)
                self.assertTrue(actor.trace['near_water_veto'])
                actor.prev=s
                actor.moves.extend([0]*8)
                actor.walking=True
                actor.t=33
                actor._before(s,water)
                self.assertEqual(actor.reason,'stalled')

    def test_copied_reference_requires_content_match(self):
        import hashlib
        from unittest.mock import patch
        from scripts import escape_reuse
        key='sample/episodes/dev/first'
        with TemporaryDirectory() as temp:
            p=Path(temp)/key
            p.mkdir(parents=True)
            h={}
            for k in ['spec.json','result.json','trace.jsonl']:
                (p/k).write_text(k)
                h[k]=hashlib.sha256((p/k).read_bytes()).hexdigest()
            with patch.dict(escape_reuse._REFERENCES,{key:{'sha256':h}}):
                self.assertTrue(escape_reuse.reused(p))
                (p/'trace.jsonl').write_text('corrupt')
                with self.assertRaises(ValueError):
                    escape_reuse.reused(p)
                (p/'result.json').write_text('new trial')
                self.assertFalse(escape_reuse.reused(p))

    def test_bank_ledge_scope(self):
        actor=EscapeWalk(Base(),revision=6)
        actor.start=dict(y=69)
        actor.t=100
        s=dict(x=0,y=70,z=1,pitch=0)
        im=np.random.RandomState(7).randint(0,255,(512,512,3),dtype=np.uint8)
        self.assertFalse(actor._bank_drop(s,im))
        actor.water_seen=(26,0,0)
        self.assertTrue(actor._bank_drop(s,im))
        self.assertFalse(actor._bank_drop(dict(s,y=69),im))
        self.assertFalse(actor._bank_drop(dict(s,x=12),im))
        actor.revision=5
        self.assertFalse(actor._bank_drop(s,im))

    def test_trigger_and_bail(self):
        actor=EscapeWalk(Base())
        view=SimpleNamespace(action_space=SimpleNamespace(no_op=lambda:dict()))
        for _ in range(9):
            actor(frame(0),view)
        self.assertEqual(actor.trigger,8)
        a=frame(0)
        a['life_stats']=dict(air=240)
        actor(a,view)
        self.assertEqual(actor.trace['handoff'],'water_or_damage')
        self.assertFalse(actor.active)

    def test_paths(self):
        ids=set()
        for split in SPLITS:
            for j in task_list(split,['u2']):
                self.assertNotIn(j['seed'],ids)
                ids.add(j['seed'])
                self.assertEqual(bool(witness(j)), j['lane']!='sealed',str(j['seed']))

    def test_judge(self):
        g=layout('pit',1,'dev')
        state=dict(x=0,y=66,z=0,air=300,life=20)
        judge=WalkScore(g,state)
        for t in range(1,20):
            self.assertFalse(judge.step(t,state,False))
        self.assertFalse(judge.step(20,dict(state,y=64),False))
        for t in range(21,40):
            self.assertFalse(judge.step(t,state,False))
        self.assertTrue(judge.step(40,state,False))
        self.assertEqual(judge.relapse,1)

    def test_features(self):
        im=np.zeros((512,512,3),np.uint8)
        im[:237]=(135,175,245)
        self.assertGreater(opening(im),.5)
        env=WalkBatch(32,121)
        model=torch.jit.script(Network(7))
        for _ in range(20):
            a=model(env.obs())[0].argmax(1)
            reward,alive,_,_=env.step(a.numpy())
            self.assertTrue(torch.all(torch.isfinite(reward)))
            self.assertEqual(len(alive),32)

    def test_seed_isolation(self):
        self.assertEqual(len(set(j['seed'] for group in SPLITS for j in task_list(group,['u2']))),56)


if __name__=='__main__':
    unittest.main()
