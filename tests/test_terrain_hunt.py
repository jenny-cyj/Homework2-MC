"""Contracts for the controlled movement experiments."""
import unittest
from unittest.mock import patch

from mc_rl.day_navigation import Step
from mc_rl.depth_gate import DepthGate, suspect
from scripts.terrain_hunt import MODES, SCENES, cases, layout, tilt30
from scripts.report_terrain_hunt import diagram


class TerrainHuntTests(unittest.TestCase):
    def test_pairs(self):
        group = cases()
        self.assertEqual(len(group),15)
        for s in SCENES:
            self.assertEqual({m for _,scene,m in group if s==scene},set(MODES))
            self.assertEqual(len({w for w,scene,_ in group if s==scene}),1)
            self.assertEqual(layout(s).count('DrawEntity'),1)
            self.assertTrue(diagram(layout(s))['blocks'])

    def test_tilt_boundary(self):
        for pitch,old,new in [(12,None,None),(12.1,'down',None),(29.9,'down',None),
                              (30,'down','down'),(45,'down','down')]:
            p=Step(0,0,64,0,0,pitch)
            self.assertEqual(suspect('clear',None,p),old)
            self.assertEqual(tilt30('clear',None,p),new)
            self.assertEqual(tilt30('caution','side_edge',p),'side_edge')
            self.assertIsNone(tilt30('block','ledge',p))

    def test_only_changes_trigger(self):
        for mode,expected in [(suspect,'call'),(tilt30,'skip')]:
            g=DepthGate(lambda frame,pitch:frame)
            with patch('mc_rl.depth_gate.suspect',mode):
                def check(t):
                    return g.check(2.5 if t>=32 else 0.,Step(t,t/8,64,0,0,15),'forward','clear',None)
                self.assertEqual(check(0)['status'],'call')
                self.assertEqual(check(6)['status'],expected)
                self.assertEqual(check(40)['verdict'],'block')
