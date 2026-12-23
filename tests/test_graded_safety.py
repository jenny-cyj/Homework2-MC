"""N2 risk ordering, final emitted buttons, lock lifetime and reset checks."""
import unittest
from unittest.mock import Mock

import numpy as np
from mc_rl.day_navigation import Step, landing_water
from mc_rl.day_safety import GroundView
from mc_rl.graded_agent import GradedAgent, grade
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.terrain_observation import Terrain
from scripts.graded_course import schedule, name, SPECIES
from survive_day.eval import AgentEnvView


class SafetyTests(unittest.TestCase):
    def setUp(self):
        env = MockSurviveEnv(action_repeat=1, privileged=False)
        self.addCleanup(env.close)
        self.view = AgentEnvView(env)
        self.obs = env.reset()
        self.obs['pov'] = np.full((512,512,3),(66,105,42),np.uint8)
        self.obs['location_stats'].update(pitch=0.,yaw=0.,ypos=64.)
        self.obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        self.obs['equipped_items']['mainhand']['type'] = 'wooden_sword'
        self.prey = Mock()
        self.prey.candidates.return_value = [[.5,.5,.08,.1,.94]]
        self.a = GradedAgent(None,self.prey)
        self.a._env = self.view
        self.a.hunting = True
        self.a.stage = 'hunt'
        self.a.scan_left = 0

    def step(self):
        start = self.a.mem.ticks
        commands = [self.a(self.obs,self.view)]
        while self.a.queue:
            commands.append(self.a(self.obs,self.view))
        self.assertEqual(self.a.mem.ticks-start,len(commands))
        return commands

    def test_grades(self):
        pose = Step(0,0,72,0,0,0)
        self.assertEqual(grade(Terrain(),pose),('caution','height'))
        self.assertEqual(grade(Terrain(detail=.31),pose),('caution','texture'))
        self.assertEqual(grade(Terrain(edge=True),pose),('block','ledge'))
        self.assertEqual(grade(Terrain(path=True),pose),('block','water'))
        self.assertEqual(grade(Terrain(mode='water',path=True),pose),('emergency','swim'))
        self.assertEqual(grade(Terrain(hot=True,path=True),pose),('emergency','lava'))

    def test_subpixel_landing_strip_is_finite(self):
        view = GroundView(self.obs['pov'])
        # The projected strip ends just below 40% of the image, but
        # both bounds quantize to the same row at 128-pixel resolution.
        self.assertEqual(landing_water(view,60.2,1.75),0.)

    def test_height_keeps_short_aim_window(self):
        self.obs['location_stats']['ypos'] = 72.
        commands = self.step()
        self.assertEqual(len(commands),2)
        self.assertTrue(all(c['forward'] and not c['jump'] for c in commands))
        self.assertEqual(self.a.stride.reason,'slow')

    def test_bank_does_not_prevent_stationary_attack(self):
        self.prey.candidates.return_value = [[.5,.5,.32,.31,.94]]
        self.obs['pov'][320:480] = (30,40,180)
        cmd = self.step()[0]
        self.assertEqual(self.a.nav_log['level'],'block')
        self.assertTrue(cmd['attack'] and not cmd['forward'])
        self.assertEqual(self.a.lock,1)

    def test_shore_wait_then_turn(self):
        self.obs['pov'][320:480] = (30,40,180)
        for i in range(4):
            commands = self.step()
            self.assertEqual(len(commands),2)
            self.assertTrue(all(not any(c[k] for k in ('attack','forward','jump','left','right'))
                                for c in commands))
            self.assertEqual(self.a.lock,1)
            self.assertIsNone(self.a.motion_policy.origin)
        self.step()
        self.assertEqual(self.a.phase,'bank')
        self.assertIsNone(self.a.lock)

    def test_single_observation_and_lateral_without_forward(self):
        self.a.sensor = Mock(return_value=Terrain(path=True,left=True))
        commands = self.step()
        self.a.sensor.assert_called_once()
        self.assertTrue(all(c['left'] and not c['right'] and not c['forward'] for c in commands))
        self.a.sensor.return_value = Terrain()
        self.assertTrue(self.step()[0]['forward'])
        self.assertEqual(self.a.lock,1)
        self.a.reset()
        self.assertIsNone(self.a.shift)
        self.assertIsNone(self.a.yielding)
        self.assertFalse(self.a.trail)

    def test_heat_overrides_attack_and_air_overrides_wait(self):
        self.step()
        self.prey.candidates.return_value = [[.5,.5,.32,.31,.94]]
        self.obs['pov'][300:420,180:320] = (230,90,0)
        commands = self.step()
        self.assertFalse(any(c['attack'] or c['forward'] for c in commands))
        self.assertIsNone(self.a.lock)
        self.assertEqual(self.a.hazard,'lava')
        self.obs['life_stats']['air'] = 240
        self.assertTrue(self.step()[0]['jump'])
        self.assertEqual(self.a.phase,'surface')

    def test_schedule(self):
        cases = schedule()
        self.assertEqual(len(cases),len(set(map(name,cases))))
        for lane in SPECIES:
            self.assertEqual([c['round'] for c in cases if c['lane']==lane],list(range(1,7)))
