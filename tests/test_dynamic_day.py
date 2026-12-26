"""U2 scheduling decisions, deadlines and survival preemption."""
import unittest
from unittest.mock import Mock
import numpy as np

from mc_rl.dynamic_day import DynamicDay
from mc_rl.features import snapshot
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.terrain_observation import Terrain
from mc_rl.unified import UnifiedDay
from mc_rl.unified_skills import Status
from survive_day.eval import AgentEnvView


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.trunk, self.prey = Mock(), Mock()
        self.trunk.candidates.return_value = []
        self.prey.candidates.return_value = []
        self.coal = Mock(return_value=[])
        self.agent = DynamicDay(self.trunk,self.prey,self.coal)
        self.agent.sensor = Mock(return_value=Terrain())
        self.pov = np.full((512,512,3),(60,110,50),np.uint8)
        self.s = dict(snapshot({}),y=64,failed_places=0)
        self.ore = [('coal_ore',(190,190,322,322),.9)]
        self.animal = [[.5,.5,.20,.25,.9]]
        self.tools = dict(wooden_pickaxe=1,wooden_sword=1,hand='wooden_sword')

    def step(self, **changes):
        self.s.update(changes)
        act = self.agent.choose({'pov':self.pov},self.s)
        self.s['ticks'] += 8
        return act

    def test_old_and_new_deadlines(self):
        for agent,stage in ((UnifiedDay(self.trunk,self.prey,self.coal),'shelter'),(self.agent,'wood')):
            agent.choose({'pov':self.pov},dict(self.s,ticks=4000,log=1))
            self.assertEqual(agent.stage,stage)
        self.step(ticks=4010,log=2)
        self.assertEqual(self.agent.active,'wood')
        self.assertEqual(self.step(log=3),'craft_planks')

    def test_risk_decays_and_late_return_sticks(self):
        self.agent.sensor.return_value = Terrain(path=True)
        self.step(ticks=7100)
        self.assertEqual(self.agent.RETURN_AT,8500)
        self.agent.sensor.return_value = Terrain()
        self.step(ticks=7300)
        self.assertEqual(self.agent.RETURN_AT,8500)
        self.step(ticks=7500)
        self.assertEqual(self.agent.RETURN_AT,10500)
        self.agent.sensor.return_value = Terrain(open_below=True)
        self.step(ticks=8500)
        self.assertEqual(self.agent.stage,'shelter')
        self.agent.sensor.return_value = Terrain()
        self.step(ticks=9100)
        self.assertEqual(self.agent.stage,'shelter')
        self.agent.reset()
        self.assertFalse(self.agent.withdrawing)
        self.assertEqual(self.agent.RETURN_AT,10500)

    def test_other_budget_bands(self):
        self.step(y=70)
        self.assertEqual(self.agent.RETURN_AT,10000)
        self.step(life=14)
        self.assertEqual(self.agent.RETURN_AT,9500)

    def test_deadline_during_rescue_survives_budget_change(self):
        self.agent.sensor.return_value = Terrain(hot=True)
        self.step(ticks=8550)
        self.assertEqual(self.agent.stage,'rescue')
        self.agent.sensor.return_value = Terrain()
        self.step(ticks=9000)
        for _ in range(3):
            self.step()
        self.assertEqual(self.agent.RETURN_AT,10500)
        self.assertEqual(self.agent.stage,'shelter')
        self.assertEqual(self.agent.retreat_reason,'deadline')

    def test_damage_overrides_crafting(self):
        self.step(log=3)
        self.step(life=17,damage_recent=3)
        self.assertEqual(self.agent.stage,'shelter')
        self.assertEqual(self.agent.retreat_reason,'damage')

    def test_coal_without_sticks_requests_wood(self):
        self.coal.return_value = self.ore
        self.step(coal=1,**self.tools)
        self.step()
        self.assertEqual(self.agent.stage,'wood')
        self.coal.assert_not_called()
        self.assertEqual(self.step(log=1),'craft_planks')
        self.assertEqual(self.step(log=0,planks=4),'craft_stick')
        self.assertEqual(self.step(stick=4,planks=2),'craft_torch')

    def test_missing_sticks_with_pickaxe(self):
        self.assertEqual(self.step(wooden_pickaxe=1,table_near=1,planks=4),'craft_stick')
        self.assertEqual(self.step(stick=4,planks=2),'craft_sword')

    def test_stalled_wood_after_4000_salvages_table(self):
        self.step(ticks=3500,log=1)
        self.step(ticks=4000)
        self.assertEqual(self.agent.active,'wood')
        self.assertEqual(self.step(ticks=4140),'craft_planks')
        self.assertEqual(self.agent.craft_goal,'table')

    def test_only_sword_can_hunt_past_8000(self):
        self.prey.candidates.return_value = self.animal
        self.assertEqual(self.step(ticks=8100,wooden_sword=1),'noop')
        self.assertEqual(self.step(),'equip_sword')
        self.assertEqual(self.step(hand='wooden_sword'),'attack')
        self.assertEqual(self.agent.active,'hunt')
        self.coal.assert_not_called()

    def test_only_pick_can_mine_past_8000(self):
        self.coal.return_value = self.ore
        self.assertEqual(self.step(ticks=8100,wooden_pickaxe=1,stick=1),'noop')
        self.assertEqual(self.step(),'equip_pickaxe')
        self.assertEqual(self.step(hand='wooden_pickaxe'),'chop')
        self.assertEqual(self.step(coal=1),'craft_torch')

    def test_single_tool_survey_looks_past_first_frame(self):
        self.assertEqual(self.step(ticks=8100,wooden_pickaxe=1,stick=2),'turn_right_big')
        self.coal.return_value = self.ore
        self.assertEqual(self.step(yaw=60),'noop')
        self.assertEqual(self.step(),'equip_pickaxe')

    def test_survey_is_bounded_and_does_not_cancel_later_confirmation(self):
        for t in range(0,48,8):
            self.step(ticks=t,wooden_sword=1)
            self.assertEqual(self.agent.active,'explore')
        self.step(ticks=48)
        self.assertEqual(self.agent.active,'wood')
        self.prey.candidates.return_value = self.animal
        self.assertEqual(self.step(ticks=96),'noop')
        self.assertEqual(self.step(),'equip_sword')

    def test_no_mine_variant_never_opens_mining(self):
        self.agent.mining_enabled = False
        self.coal.return_value = self.ore
        self.step(coal=1,stick=1,**self.tools)
        self.step()
        self.coal.assert_not_called()
        self.assertEqual(self.agent.active,'explore')

    def test_close_unarmed_attempt_has_small_budget(self):
        self.prey.candidates.return_value = [[.5,.5,.05,.10,.9]]
        self.step()
        self.assertEqual(self.agent.active,'wood')
        self.prey.candidates.return_value = self.animal
        self.step(ticks=48)
        self.step()
        self.assertEqual(self.agent.stage,'hunt')
        self.step(ticks=216)
        self.assertEqual(self.agent.stage,'wood')
        self.assertEqual(self.agent.ready['hunt'],696)

    def test_opportunity_scoring_and_commitment(self):
        self.prey.candidates.return_value = self.animal
        self.coal.return_value = self.ore
        self.step(**self.tools,stick=1,meat=1)
        self.step()
        self.assertEqual(self.agent.active,'mine')
        self.step(hand='wooden_pickaxe')
        self.assertEqual(self.agent.active,'mine')
        self.agent.reset()
        self.step(meat=0)
        self.step()
        self.assertEqual(self.agent.active,'hunt')

    def test_no_option_switch_when_cutting(self):
        self.step(log=1)
        self.agent.skills['wood'].controller.heading=0.
        self.prey.candidates.return_value = self.animal
        self.prey.candidates.reset_mock()
        self.step(ticks=4000,log=2)
        self.prey.candidates.assert_not_called()
        self.assertEqual(self.agent.stage,'wood')

    def test_wood_stall_relocates_and_gain_resets_clock(self):
        self.step(ticks=3000)
        self.step(ticks=3640)
        self.assertEqual(self.agent.phase,'relocate')
        self.step(ticks=4200,log=1)
        self.step(ticks=4280)
        self.assertNotEqual(self.agent.phase,'relocate')
        self.assertEqual(self.agent.wood_progress,4200)

    def test_shelter_even_without_tools_and_no_late_hunt(self):
        self.prey.candidates.return_value = self.animal
        self.step(ticks=10400)
        self.assertEqual(self.agent.active,'shelter')
        self.prey.candidates.assert_not_called()

    def test_health_overrides_live_target(self):
        self.prey.candidates.return_value = self.animal
        self.step(**self.tools)
        self.step()
        self.step(life=9)
        self.assertEqual(self.agent.active,'shelter')
        self.assertIsNone(self.agent.lock)

    def test_eat_before_retreat_when_safe(self):
        self.assertEqual(self.step(meat=1,beef=1,food=10,hand='beef'),'eat')
        self.step(food=13,meat=0,beef=0)
        self.assertEqual(self.agent.stage,'wood')
        self.step(food=10)
        self.assertEqual(self.agent.stage,'shelter')

    def test_tree_recheck_after_eating_never_replays_swing(self):
        self.step()
        self.agent.skills['wood'].controller.heading = 45.
        self.step(meat=1,food=15)
        self.assertEqual(self.step(meat=0,food=18),'turn_right')
        self.assertEqual(self.agent.phase,'recheck_tree')
        self.step(yaw=45)
        self.assertIsNone(self.agent.tree_hint)

    def test_recovery_and_fresh_evidence_after_danger(self):
        self.coal.return_value = self.ore
        self.step(**self.tools)
        self.agent.sensor.return_value = Terrain(hot=True)
        self.step()
        self.assertEqual(self.agent.stage,'rescue')
        self.assertFalse(self.agent.opportunities.boxes)
        self.agent.sensor.return_value = Terrain()
        for _ in range(3):
            self.step()
        self.step()
        self.assertEqual(self.agent.phase,'confirm')

    def test_partial_workbench_and_failed_craft(self):
        self.step(ticks=10200,log=1)
        self.assertEqual(self.step(log=0,planks=4),'craft_table')
        self.step(planks=0,crafting_table=1)
        self.assertEqual(self.agent.skills['craft'].status,Status.SUCCESS)
        self.agent.reset()
        self.step(ticks=0,crafting_table=0,log=3)
        self.step(ticks=480)
        self.assertFalse(self.agent.withdrawing)
        self.assertEqual(self.agent.active,'wood')

    def test_sword_only_recipe(self):
        self.step(ticks=10200,log=2)
        self.assertEqual(self.agent.craft_goal,'sword')
        self.assertEqual(self.step(log=0,planks=8),'craft_stick')
        self.assertEqual(self.step(stick=4,planks=6),'craft_table')
        self.assertEqual(self.step(planks=2,crafting_table=1),'place_table')
        self.assertEqual(self.step(crafting_table=0,table_near=1),'craft_sword')
        self.step(wooden_sword=1,planks=0)
        self.assertEqual(self.agent.skills['craft'].status,Status.SUCCESS)

    def test_queue_clipped_at_deadline(self):
        env = MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(env.close)
        view = AgentEnvView(env)
        obs = env.reset()
        obs['pov'] = self.pov
        obs['location_stats'].update(ypos=64.,pitch=0.,yaw=0.)
        self.agent._env=view
        self.agent.mem.ticks=10497
        self.agent._start_skill('mine', dict(self.s,ticks=10497), 'test')
        self.agent.skills['mine'].swings = 1
        obs['inventory'].update(wooden_pickaxe=1)
        obs['equipped_items']['mainhand']['type'] = 'wooden_pickaxe'
        for _ in range(3):
            self.assertTrue(self.agent(obs,view)['attack'])
        self.assertFalse(self.agent(obs,view)['attack'])
        self.assertEqual(self.agent.stage,'shelter')
        self.assertEqual(self.agent.mem.ticks-len(self.agent.queue),10501)
