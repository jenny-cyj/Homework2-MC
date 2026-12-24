"""Verify emitted turn rates including recovery, timing and terrain vetoes."""
import unittest
from unittest.mock import Mock

import numpy as np
from mc_rl.adaptive_aim import AdaptiveAim, BrakingAim, yaw_limit
from mc_rl.fast_aim import TURN_RATE, correction
from mc_rl.graded_agent import RGBNavigation
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView


class TurnTest(unittest.TestCase):
    def setUp(self):
        env = MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(env.close)
        self.view = AgentEnvView(env)
        self.obs = env.reset()
        self.obs['pov'] = np.full((512,512,3),(66,105,42),np.uint8)
        self.obs['location_stats'].update(pitch=0.,yaw=0.,ypos=64.)
        self.obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        self.obs['equipped_items']['mainhand']['type'] = 'wooden_sword'
        self.prey = Mock()
        self.a = self.make_agent(AdaptiveAim)

    def make_agent(self,cls):
        agent = cls(None,self.prey)
        agent._env = self.view
        agent.hunting = True
        agent.stage = 'hunt'
        agent.scan_left = 0
        return agent

    def step(self,boxes,agent=None):
        agent = agent or self.a
        self.prey.candidates.return_value = boxes
        before = agent.mem.ticks
        commands = [agent(self.obs,self.view)]
        while agent.queue:
            commands.append(agent(self.obs,self.view))
        self.assertEqual(agent.mem.ticks-before,len(commands))
        return commands

    def test_center_equivalence_and_symmetry(self):
        for x in (.0,.01,.03,.06):
            self.assertAlmostEqual(self.a.yaw_correction(x),correction(x))
        rates = [self.a.yaw_correction(d/1000) for d in range(501)]
        self.assertEqual(rates,sorted(rates))
        self.assertEqual(rates[-1],8)
        self.assertEqual(yaw_limit(.13),4)
        for x in (.06,.13,.27,.45):
            self.assertEqual(self.a.yaw_correction(x),-self.a.yaw_correction(-x))

    def test_same_pitch_faster_yaw_no_walk(self):
        boxes = [[.90,.65,.19,.21,.95]]
        slow = self.step(boxes,self.make_agent(RGBNavigation))
        fast = self.step(boxes)
        self.assertEqual(len(fast),2)
        for original,new in zip(slow,fast):
            self.assertEqual(original['camera'][0],new['camera'][0])
            self.assertEqual(original['camera'][1],TURN_RATE)
            self.assertEqual(new['camera'][1],8.)
            self.assertFalse(new['forward'] or new['jump'] or new['attack'])

    def test_recovery_only_at_horizontal_edge(self):
        self.step([[.92,.5,.15,.18,.96]])
        self.obs['location_stats']['yaw'] = 16.
        commands = self.step([])
        self.assertEqual(len(commands),2)
        self.assertEqual(self.a.phase,'recover_target')
        self.assertTrue(all(c['camera'][1]==12 and not c['forward'] for c in commands))
        self.assertEqual(self.a.recovery_yaw_limit([.5,.98],True,2),TURN_RATE)
        self.assertEqual(self.a.recovery_yaw_limit([.92,.5],True,8),4.)
        self.assertEqual(self.a.recovery_yaw_limit([.92,.5],True,14),TURN_RATE)
        self.a.phase='seek_drop'
        self.assertEqual(self.a.recovery_yaw_limit([.92,.5],True,2),TURN_RATE)

    def test_water_cancels_move_and_camera(self):
        self.obs['pov'][310:500] = (20,50,170)
        commands = self.step([[.64,.5,.09,.10,.92]])
        self.assertEqual(self.a.phase,'yield_path')
        for c in commands:
            self.assertFalse(c['forward'] or c['attack'] or c['jump'])
            np.testing.assert_equal(c['camera'],[0.,0.])

    def test_centered_hit(self):
        commands = self.step([[.5,.5,.25,.25,.96]])
        self.assertTrue(commands[0]['attack'])
        self.assertEqual(self.a.phase,'strike')

    def test_brake_on_expansion_once_while_aiming(self):
        a = self.make_agent(BrakingAim)
        self.assertTrue(self.step([[.54,.5,.13,.13,.9]],a)[0]['forward'])
        pause = self.step([[.54,.5,.16,.16,.9]],a)
        self.assertIn('brake',a.feedback)
        self.assertEqual(len(pause),2)
        for c in pause:
            self.assertFalse(c['forward'] or c['jump'])
            self.assertGreater(c['camera'][1],0.)
        self.assertTrue(self.step([[.54,.5,.18,.18,.9]],a)[0]['forward'])
        self.assertTrue(self.step([[.5,.5,.24,.24,.9]],a)[0]['attack'])

    def test_short_loss_brakes_then_resumes(self):
        a = self.make_agent(BrakingAim)
        self.step([[.55,.5,.16,.16,.91]],a)
        for _ in range(4):
            pause = self.step([],a)
            self.assertEqual(len(pause),2)
            self.assertIn('brake',a.feedback)
            self.assertTrue(all(not c['forward'] for c in pause))
            self.assertGreater(pause[0]['camera'][1],0.)
        self.assertTrue(self.step([],a)[0]['forward'])
        self.assertNotIn('brake',a.feedback)

    def test_no_brake_when_receding_or_seeking_drops(self):
        a = self.make_agent(BrakingAim)
        for size in (.18,.16,.13):
            self.assertTrue(self.step([[.5,.5,size,size,.9]],a)[0]['forward'])
        self.assertTrue(self.step([],a)[0]['forward'])
        self.step([[.5,.5,.23,.23,.9]],a)
        a.impact = (a.mem.ticks,(0.,2.))
        self.step([],a)
        self.assertTrue(self.step([],a)[0]['forward'])
        self.assertEqual(a.phase,'seek_drop')
        self.assertNotIn('brake',a.feedback)

    def single_agent(self):
        from mc_rl.graph_aim import GraphAim

        # Avoid capturing CUDA graphs in unit tests. Use T1's detector with
        # the real interval selector and action queue.
        class TestAim(GraphAim):
            def __init__(self,trunk,prey):
                AdaptiveAim.__init__(self,trunk,prey)
                self.single = True
        return self.make_agent(TestAim)

    def test_single_only_near_and_visible(self):
        agent = self.single_agent()
        for size,expected in [(.12,2),(.14,1),(.16,1),(.13,2)]:
            self.assertEqual(len(self.step([[.5,.5,size,size,.96]],agent)),expected)
            self.assertAlmostEqual(agent.tracking,agent.mem.ticks/8)
            self.assertNotIn('relocked',agent.feedback)
        self.assertEqual(len(self.step([],agent)),2)

    def test_single_attack_has_same_cooldown_and_press_duration(self):
        agent = self.single_agent()
        hits,held = [],[]
        for t in range(17):
            cmd = self.step([[.5,.5,.24,.24,.96]],agent)
            self.assertEqual(len(cmd),1)
            if agent.phase=='strike':
                hits.append(t)
            if cmd[0]['attack']:
                held.append(t)
        self.assertEqual(hits,[0,16])
        self.assertEqual(held,[*range(8),16])

    def test_single_does_not_shorten_safety_action(self):
        agent = self.single_agent()
        self.obs['pov'][310:500] = (20,50,170)
        commands = self.step([[.55,.5,.15,.16,.96]],agent)
        self.assertEqual(agent.phase,'yield_path')
        self.assertEqual(len(commands),2)
        self.assertFalse(any(c['forward'] or c['attack'] for c in commands))
