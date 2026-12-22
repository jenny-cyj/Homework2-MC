"""Survival integration checks. Synthetic inventory is used only in these tests."""
import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.day_controller import DayController
from mc_rl.day_vision import decode
from mc_rl.day_guard import GuardedDayController
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.tasks import TASK_INDEX
from survive_day.eval import AgentEnvView, agent_pov_size


class DayTests(unittest.TestCase):
    def setUp(self):
        self.trunk = Mock()
        self.trunk.candidates.return_value = []
        self.prey = Mock()
        self.prey.candidates.return_value = [[.5, .5, .3, .3, .95]]
        self.agent = DayController(self.trunk, self.prey)
        base = MockSurviveEnv(privileged=False)
        self.addCleanup(base.close)
        raw = base.reset()
        mem = EpisodeMemory()
        mem.observe(snapshot(raw))
        self.state = snapshot(raw, mem)
        self.obs = {'pov':np.zeros((512,512,3), dtype=np.uint8)}

    def act(self, **kw):
        state = dict(self.state, **kw)
        macro = self.agent.choose(self.obs, state)
        self.assertTrue(action_mask(state)[MACRO_INDEX[macro]], macro)
        return macro

    def test_both_tools_before_hunting(self):
        for task in ('nightfall','survive_day'):
            self.agent = DayController(self.trunk, self.prey, task)
            self.assertEqual(self.agent.task_index, TASK_INDEX[task])
            self.assertEqual(agent_pov_size(self.agent), (512, 512))
            self.act()
            self.assertEqual(self.agent.stage, 'wood')
            self.assertEqual(self.act(log=3), 'craft_planks')
            self.assertEqual(self.act(planks=12), 'craft_stick')
            self.assertEqual(self.act(planks=10, stick=4), 'craft_table')
            self.assertEqual(self.act(planks=6, stick=4, crafting_table=1), 'place_table')
            self.assertEqual(self.act(planks=6, stick=4, table_near=1), 'craft_sword')
            self.assertEqual(self.act(planks=4, stick=3, table_near=1, wooden_sword=1), 'craft_pickaxe')
            self.assertEqual(self.act(wooden_sword=1, wooden_pickaxe=1), 'equip_sword')
            self.assertEqual(self.act(wooden_sword=1, wooden_pickaxe=1, hand='wooden_sword'), 'attack')

    def test_timeout_salvage_and_stop(self):
        self.assertEqual(self.act(ticks=4000, log=1), 'craft_planks')
        self.assertEqual(self.act(ticks=4008, planks=4), 'craft_table')
        self.assertEqual(self.act(ticks=4016, crafting_table=1), 'attack')
        self.assertEqual(self.act(ticks=8000, pitch=60), 'sneak')
        self.assertEqual(self.act(ticks=8008, pitch=60), 'dig_down')
        self.assertEqual(self.act(ticks=8056, y=61, dirt=3), 'seal_above')
        self.assertEqual(self.act(ticks=8088, y=61, sky=0, sealed=1), 'sneak')
        self.assertEqual(self.agent.stage, 'inside')
        self.assertEqual(self.prey.candidates.call_count, 1)

    def test_meals_and_no_food_exercise(self):
        self.agent.hunting = True
        self.assertEqual(self.act(meat=1, beef=1, food=20), 'attack')
        self.assertEqual(self.act(meat=1, beef=1, food=18), 'equip_meat')
        self.assertEqual(self.act(meat=1, beef=1, food=18, hand='beef'), 'eat')
        self.assertEqual(self.act(meat=2, beef=2, food=20), 'look_down')
        self.assertTrue(self.agent.retired)
        self.assertEqual(self.act(pitch=60), 'dig_down')
        self.assertEqual(self.act(pitch=85, y=61, dirt=3), 'seal_above')
        self.assertEqual(self.act(meat=1, beef=1, food=17, hand='beef', ticks=14000,
                                  y=61, sky=0, sealed=1), 'eat')
        self.assertEqual(self.act(ticks=14040, y=61, sky=0, sealed=1), 'sneak')

    def test_water_and_emergency(self):
        self.assertEqual(self.act(air=160, ticks=8320, life=8), 'forward_jump')
        self.assertEqual(self.agent.stage, 'surface')
        self.agent.reset()
        self.assertFalse(self.agent.retired)
        self.obs['pov'][:,:,2] = 180
        self.assertEqual(self.act(life=10, pitch=60), 'sneak')
        self.assertEqual(self.act(pitch=60), 'turn_right_big')
        self.assertIsNone(self.agent.shaft)
        self.assertEqual(self.agent.phase, 'relocate')
        self.obs['pov'].fill(0)
        self.assertEqual(self.act(pitch=60), 'dig_down')
        self.prey.candidates.assert_not_called()

    def test_shelter_interrupts_chase_and_failed_meal(self):
        self.agent.hunting = True
        self.assertEqual(self.act(ticks=7992), 'attack')
        self.assertEqual(self.act(ticks=8000, meat=1, beef=1, food=17), 'look_down')
        self.agent.reset()
        for n in range(6):
            self.assertEqual(self.act(ticks=n*16, meat=1, beef=1, food=16), 'equip_meat')
        self.act(ticks=96, meat=1, beef=1, food=16)
        self.assertEqual(self.agent.stage, 'wood')

    def test_episode_reset_and_public_interface(self):
        for repeat in (1, 8):
            base = MockSurviveEnv(action_repeat=repeat, privileged=False)
            self.addCleanup(base.close)
            view = AgentEnvView(base)
            base.reset()
            base.inv['log'] = 3
            obs = base._obs()
            obs, _, _, _ = base.step(self.agent(obs,view))
            self.assertEqual(self.agent.macros, ['craft_planks'])
            self.assertFalse(self.agent.retired)
            for _ in range(360//repeat-1):
                obs, _, _, _ = base.step(self.agent(obs,view))
            self.assertIn('craft_pickaxe', self.agent.macros)
            self.assertIn('equip_sword', self.agent.macros)
            base.inv['beef'] = 2
            base.food = 18
            obs = base._obs()
            for _ in range(640//repeat):
                obs, _, _, _ = base.step(self.agent(obs,view))
            self.assertEqual(base.food, 20)
            self.assertEqual(self.agent.stage, 'inside')
            self.assertTrue(base.sealed)
            self.assertEqual(self.agent.mem.sealed, 1)

    def test_guard_early_exit_and_reset(self):
        self.agent = GuardedDayController(self.trunk, self.prey)
        self.agent.hunting = True
        self.assertEqual(self.act(life=18, damage_recent=2), 'attack')
        self.assertEqual(self.act(life=17, damage_recent=3), 'look_down')
        self.assertEqual(self.agent.risk_reason, 'damage')
        self.assertEqual(self.act(life=20, damage_recent=0, pitch=60), 'dig_down')
        self.agent.reset()
        self.assertIsNone(self.agent.risk_reason)
        self.agent.hunting = True
        self.act(y=77)
        for _ in range(4):
            self.act(y=60, sky=0, light=0)
            self.assertFalse(self.agent.retired)
        self.act(y=60, sky=1, light=15)
        self.assertEqual(self.agent.dark_steps, 0)
        for _ in range(5):
            self.act(y=60, sky=0, light=0)
        self.assertEqual(self.agent.risk_reason, 'dark_descent')
        self.assertTrue(self.agent.retired)

    def test_single_class_decode(self):
        pred = np.array([[0, 0, 30, 50, .9], [0, 0, 30, 50, .8],
                         [230, 220, 20, 20, .2]], dtype=np.float32).T
        self.assertEqual(decode(pred, .95), [])
        result = decode(pred, .25)
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0], [7.5/512, 12.5/512, 15/512, 25/512, .9])
