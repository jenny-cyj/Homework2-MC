"""Demand scheduling, camera changes, and arbitration of actual macro buttons."""
import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from mc_rl.day_navigation import Step
from mc_rl.depth_gate import DepthGate, suspect
from mc_rl.graded_agent import RGBNavigation
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.terrain_observation import Terrain
from survive_day.eval import AgentEnvView


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.p = Step(0,0,72,0,179,0)
        self.infer = Mock(return_value=0.)
        self.gate = DepthGate(self.infer)

    def check(self, t, level='caution', reason='height', action='forward', **changes):
        return self.gate.check(None, replace(self.p,t=t,**changes), action,level,reason)

    def test_hard_veto(self):
        for level, reason in [('emergency','lava'),('emergency','swim'),('block','ledge'),
                              ('block','blind'),('block','water')]:
            self.assertEqual(self.check(0,level,reason),{'status':'veto'})
        self.infer.assert_not_called()

    def test_cache(self):
        self.check(0)
        self.assertEqual(self.check(2,yaw=-179)['status'],'reuse')
        for change in [dict(yaw=160),dict(x=.8),dict(y=73),dict(pitch=15)]:
            self.gate.reset()
            self.check(0)
            self.assertEqual(self.check(2,**change)['status'],'call')
        self.assertEqual(self.check(8,pitch=15)['status'],'call')

    def test_periodic(self):
        for action,interval in [('forward',32),('forward_jump',12)]:
            self.gate.reset()
            self.assertEqual(self.check(0,'clear',None,action)['trigger'],'periodic')
            self.assertEqual(self.check(interval-1,'clear',None,action)['status'],'skip')
            self.assertEqual(self.check(interval,'clear',None,action)['status'],'call')
        self.assertEqual(suspect('clear',None,replace(self.p,pitch=60)),'down')

    def test_probe_and_reset(self):
        self.infer.return_value=2.
        self.assertEqual(self.check(0)['verdict'],'inspect')
        result=self.check(2)
        self.assertEqual((result['trigger'],result['verdict']),('recheck','block'))
        self.gate.reset()
        self.assertEqual(self.check(0)['verdict'],'inspect')
        self.infer.return_value=0.
        self.assertEqual(self.check(8,pitch=15)['verdict'],'pass')
        self.infer.return_value=2.5
        self.assertEqual(self.check(16,pitch=60)['verdict'],'block')

    def test_invalid_height(self):
        for value in (None,float('nan'),float('inf')):
            self.gate.reset()
            self.infer.return_value=value
            self.assertEqual(self.check(0)['verdict'],'unknown')

    def test_emitted_buttons(self):
        env = MockSurviveEnv(action_repeat=1, privileged=False)
        self.addCleanup(env.close)
        view=AgentEnvView(env)
        obs=env.reset()
        obs['pov']=np.full((512,512,3),(66,105,42),np.uint8)
        obs['location_stats'].update(pitch=0.,yaw=0.,ypos=64.)
        obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        obs['equipped_items']['mainhand']['type']='wooden_sword'
        prey=Mock()
        prey.candidates.return_value=[[.5,.5,.08,.1,.94]]
        agent=RGBNavigation(None,prey)
        agent.depth_gate=self.gate
        for h,terrain,verdict in [(0.,Terrain(),'pass'),(2.5,Terrain(),'inspect'),
                                  (3.,Terrain(),'block'),(0.,Terrain(path=True),None)]:
            agent.reset()
            self.assertIsNone(self.gate.last)
            agent.sensor=Mock(return_value=terrain)
            agent._env=view
            agent.hunting=True
            agent.stage='hunt'
            agent.scan_left=0
            self.infer.return_value=h
            buttons=[agent(obs,view)]
            while agent.queue:
                buttons.append(agent(obs,view))
            self.assertEqual(agent.nav_log['depth'].get('verdict'),verdict)
            self.assertEqual(any(c['forward'] for c in buttons),verdict=='pass')
            if verdict=='inspect':
                self.assertGreater(sum(c['camera'][0] for c in buttons),0)
