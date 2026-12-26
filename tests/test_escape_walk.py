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
