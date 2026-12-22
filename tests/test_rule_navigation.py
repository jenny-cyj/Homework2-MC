"""Checks on the final emitted commands, including B's interrupts after a proposal."""
import unittest
from unittest.mock import Mock

import numpy as np
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.navigation_agent import IntegratedAgent, RuleAgent
from mc_rl.rule_motion import Goal, RuleMotion
from survive_day.eval import AgentEnvView


def grass():
    return np.full((512,512,3),(66,105,42),np.uint8)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.s = dict(x=0.,y=65.,z=0.,pitch=0.,yaw=0.,ticks=0)
        self.m = RuleMotion()
        self.pov = grass()

    def plan(self,t,goal,allowed=True):
        self.s['ticks']=t
        step=self.m.plan(goal,self.pov,self.s)
        self.m.executed(self.s,allowed)
        return step

    def test_8_ticks_not_eight_decisions(self):
        for name in ('explore','chase','wood','pickup'):
            self.m.reset()
            for t in (0,2,4,6):
                self.assertEqual(self.plan(t,Goal(name)).action,'forward')
            self.assertEqual(self.plan(8,Goal(name)).action,'forward_jump')
            self.assertEqual(self.plan(16,Goal(name)).side,'right')
            self.assertEqual(self.plan(24,Goal(name)).action,'turn_right_big')

    def test_veto_and_goal_changes_restart_measurement(self):
        self.plan(0,Goal('chase',lock=1),False)
        self.assertEqual(self.plan(8,Goal('chase',lock=1)).reason,'walk')
        self.assertEqual(self.plan(16,Goal('chase',lock=2)).reason,'walk')
        self.assertEqual(self.plan(24,Goal('pickup',lock=2)).reason,'walk')
        self.s.update(yaw=60)
        self.assertEqual(self.plan(32,Goal('pickup',lock=2)).reason,'walk')

    def test_side_lane_and_lava(self):
        g=Goal('chase')
        self.plan(0,g)
        self.plan(8,g)
        self.pov[340:420,402:472]=(10,25,195)
        self.assertEqual(self.plan(16,g).side,'left')
        self.pov[330:420,100:145]=(0,0,200)
        self.assertEqual(self.plan(18,g,False).reason,'unsafe_side')
        self.pov[330:420,200:289]=(227,98,6)
        self.assertEqual(self.plan(20,g,False).reason,'lava')

    def test_real_progress_does_not_trigger_step(self):
        self.plan(0,Goal('pickup'))
        self.s.update(z=1.2)
        self.assertEqual(self.plan(8,Goal('pickup')).action,'forward')


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.env=MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(self.env.close)
        self.view=AgentEnvView(self.env)
        self.obs=self.env.reset()
        self.obs['pov']=grass()
        self.obs['location_stats'].update(pitch=0.,yaw=0.,ypos=64.)
        self.tree,self.prey=Mock(),Mock()
        self.tree.candidates.return_value=[]
        self.prey.candidates.return_value=[]
        self.a=IntegratedAgent(self.tree,self.prey)
        self.a._env=self.view

    def arm(self):
        self.obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        self.obs['equipped_items']['mainhand']['type']='wooden_sword'
        self.a.hunting=True
        self.a.stage='hunt'
        self.a.scan_left=0

    def step(self):
        a=self.a
        start=a.mem.ticks
        cmd=a(self.obs,self.view)
        self.assertEqual(a.mem.ticks-start,len(a.queue)+1)
        while a.queue:
            a(self.obs,self.view)
        return cmd

    def test_woodland_recovery_is_distinct_from_target_recovery(self):
        self.a.since_log=36
        self.a.progress=0
        self.step()
        self.assertEqual(self.a.phase,'recover')
        self.assertIsNone(self.a.column)
        self.assertEqual(self.a.relocating,3)

    def test_b_inspects_a_treetop_stride_and_cancels_motion_state(self):
        self.obs['location_stats']['ypos']=72.
        self.tree.candidates.return_value=[[.5,.5,.14,.22,.92]]
        cmd=self.step()
        self.assertEqual(self.a.goal.skill,'wood')
        self.assertEqual(self.a.probe_log['event'],'start')
        self.assertFalse(cmd['forward'] or cmd['jump'] or cmd['attack'])
        self.assertIsNone(self.a.approach_from)
        self.assertIsNone(self.a.motion_policy.origin)
        self.assertEqual(self.a.mem.ticks,8)

    def test_explore_and_hot_override(self):
        self.arm()
        cmd=self.step()
        self.assertTrue(cmd['jump'] and cmd['forward'])
        self.assertEqual(self.a.goal.skill,'explore')
        self.obs['pov'][310:411,201:303]=(255,100,0)
        cmd=self.step()
        self.assertEqual(self.a.hazard,'lava')
        self.assertFalse(cmd['jump'] or cmd['forward'])

    def test_pickup_steps_after_eight_ticks(self):
        self.arm()
        a=self.a
        a.bearing=0
        a.lock=a.serial=1
        a.seen=(0,[.5,.5,.18,.22,.8],0.,0.,0.)
        a.pick_until=16
        a.impact=(0,(float(self.obs['location_stats']['xpos']),float(self.obs['location_stats']['zpos'])+2))
        for t in range(0,10,2):
            cmd=self.step()
            self.assertEqual(a.goal.skill,'pickup')
            self.assertEqual(bool(cmd['jump']),t>=8)
            self.assertTrue(cmd['forward'])
        self.obs['inventory']['beef']=2
        self.step()
        self.assertNotEqual(a.phase,'seek_drop')
        self.assertIsNone(a.motion_policy.origin)

    def test_cancelled_chase_has_no_queued_side_attack_or_aim(self):
        self.arm()
        self.prey.candidates.return_value=[[.58,.5,.08,.1,.94]]
        self.obs['location_stats']['ypos']=72.
        cmd=self.step()
        self.assertEqual(self.a.phase,'inspect')
        self.assertIsNone(self.a.aim_camera)
        self.assertFalse(any(cmd[k] for k in ('forward','jump','attack','right','left')))
        self.assertGreater(cmd['camera'][0],0)
        self.assertEqual(cmd['camera'][1],0)
        self.obs['life_stats']['air']=240
        cmd=self.step()
        self.assertTrue(cmd['jump'])
        self.assertEqual(self.a.phase,'surface')
        self.assertIsNone(self.a.origin)

    def test_explicit_ablation_has_same_aim_but_no_height_probe(self):
        self.a=RuleAgent(self.tree,self.prey)
        self.a._env=self.view
        self.arm()
        self.prey.candidates.return_value=[[.58,.5,.08,.1,.94]]
        self.obs['location_stats']['ypos']=72.
        cmd=self.step()
        self.assertEqual(self.a.goal.skill,'chase')
        self.assertTrue(cmd['forward'])
        self.assertEqual(self.a.mem.ticks,2)

    def test_episode_reset(self):
        self.arm()
        self.step()
        self.assertTrue(self.a.trail)
        self.a.reset()
        self.assertFalse(self.a.trail)
        self.assertIsNone(self.a.motion_policy.origin)
        self.assertIsNone(self.a.lock)
        self.assertEqual(self.a.mem.ticks,0)


class TimingTests(unittest.TestCase):
    def stall(self, movement_ticks, cadence):
        from mc_rl.day_navigation import Step, stuck_reason
        from mc_rl.navigation_agent import TimedNavigation
        history = [Step(t,0,64,0,0,0,action='forward' if t<movement_ticks else 'look_level')
                   for t in range(0,80,cadence)]
        p = Step(80,0,64,0,0,0)
        return stuck_reason(history,p), stuck_reason(history,p,TimedNavigation.min_move_ticks)

    def test_three_short_moves_do_not_cost_three_long_moves(self):
        self.assertEqual(self.stall(6,2),('blocked',None))
        self.assertEqual(self.stall(22,2),('blocked',None))
        self.assertEqual(self.stall(24,2),('blocked','blocked'))
        self.assertEqual(self.stall(24,8),('blocked','blocked'))

    def test_short_moves_do_not_disable_spin_recovery(self):
        from mc_rl.day_navigation import Step, stuck_reason
        from mc_rl.navigation_agent import TimedNavigation
        h = [Step(t,0,64,0,0,0,'bank','turn_left_big') for t in range(0,32,8)]
        self.assertEqual(stuck_reason(h,Step(32,0,64,0,0,0),TimedNavigation.min_move_ticks),'spin')

    def test_successful_short_escapes_can_still_form_a_cycle(self):
        from mc_rl.day_navigation import Step
        from mc_rl.navigation_agent import TimedNavigation
        a=TimedNavigation(None,None)
        a.reset()
        a.stage='hunt'

        def finish(t,x,reason='blocked'):
            a.rescue=dict(reason=reason)
            a._release(Step(t,x,69,0,0,0),True)

        for i in range(4):
            finish(120*i,3*i)
            self.assertFalse(a.retired)
        finish(480,9,'swim')
        for i in range(3):
            finish(600+120*i,9+i%2*3)
            self.assertFalse(a.retired)
        finish(960,12)
        self.assertTrue(a.retired)
        self.assertEqual(a.risk_reason,'route_cycle')
        a.reset()
        self.assertFalse(a.dry_exits)
