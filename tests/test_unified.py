import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.features import snapshot
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.terrain_observation import Terrain
from mc_rl.unified import UnifiedDay, build_unified
from mc_rl.unified_skills import Status, Proposal
from survive_day.eval import AgentEnvView


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        self.pov = np.full((512,512,3),(60,110,50),np.uint8)
        self.trunk, self.prey = Mock(), Mock()
        self.trunk.candidates.return_value = []
        self.prey.candidates.return_value = []
        self.minerals = Mock(return_value=[])
        self.a = UnifiedDay(self.trunk, self.prey, self.minerals)
        self.a.sensor = Mock(return_value=Terrain())
        self.s = dict(snapshot({}), wooden_pickaxe=1, wooden_sword=1, hand='wooden_sword', y=64.)
        self.animal = [[.5,.5,.20,.25,.9]]
        self.ore = [('coal_ore',(190,190,322,322),.9)]

    def step(self, **state):
        self.s.update(state)
        action = self.a.choose({'pov':self.pov},self.s)
        self.s['ticks'] += 8
        return action

    def test_tools_gate_and_craft_latch(self):
        self.step(wooden_pickaxe=0,wooden_sword=0)
        self.assertEqual(self.a.stage,'wood')
        self.assertEqual(self.step(log=3),'craft_planks')
        self.assertEqual(self.step(log=0,planks=12),'craft_stick')
        self.assertEqual(self.a.stage,'craft')
        self.prey.candidates.assert_not_called()
        self.minerals.assert_not_called()
        self.step(wooden_pickaxe=1,wooden_sword=1)
        self.assertEqual(self.a.stage,'explore')

    def test_stone_and_one_frame_do_not_commit(self):
        self.minerals.return_value = [('stone',(10,10,400,400),.99)]
        self.prey.candidates.return_value = self.animal
        self.assertEqual(self.step(),'noop')
        self.prey.candidates.return_value = []
        self.step()
        self.assertEqual(self.a.stage,'explore')

    def test_no_mining_arm_skips_detector_and_inventory_trigger(self):
        self.a = UnifiedDay(self.trunk, self.prey, self.minerals, mining=False)
        self.minerals.return_value = self.ore
        self.step(coal=1, torch=4)
        self.step()
        self.assertEqual(self.a.stage, 'explore')
        self.prey.candidates.return_value = self.animal
        self.step()
        self.step()
        self.assertEqual(self.a.stage, 'hunt')
        self.step(meat=2)
        self.assertEqual(self.a.stage, 'shelter')
        self.minerals.assert_not_called()
        self.assertFalse(self.a.lit)
        self.a.reset()
        self.assertFalse(self.a.mining_enabled)

    def test_tie_hunt_until_inventory_changes(self):
        self.prey.candidates.return_value = self.animal
        self.minerals.return_value = self.ore
        self.step()
        self.step()
        self.assertEqual(self.a.stage,'hunt')
        self.assertIsNotNone(self.a.lock)
        self.step()
        self.assertEqual(self.minerals.call_count,2)
        self.step(meat=1)
        self.assertIsNone(self.a.lock)
        self.assertEqual(self.a.skills['hunt'].status,Status.SUCCESS)
        self.step()
        self.assertEqual(self.a.stage,'mine')

    def test_first_coal_wins_and_pickup_verified(self):
        self.minerals.return_value = self.ore
        self.step()
        self.prey.candidates.return_value = self.animal
        self.assertEqual(self.step(),'equip_pickaxe')
        self.assertEqual(self.step(hand='wooden_pickaxe'),'chop')
        self.assertEqual(self.step(),'chop')
        self.assertEqual(self.step(),'forward')
        self.assertEqual(self.a.goal.skill,'pickup')
        self.assertEqual(self.step(coal=1,stick=2),'craft_torch')
        self.assertEqual(self.step(coal=0,torch=4,pitch=45),'place_torch')
        self.assertFalse(self.a.lit)
        self.step(torch=3)
        self.assertTrue(self.a.lit)
        self.assertEqual(self.a.skills['mine'].status,Status.SUCCESS)

    def test_tie_with_meat_prefers_mine(self):
        self.prey.candidates.return_value = self.animal
        self.minerals.return_value = self.ore
        self.step(meat=1)
        self.step()
        self.assertEqual(self.a.stage,'mine')

    def test_timeout_releases_and_cools_down(self):
        self.prey.candidates.return_value = self.animal
        self.step()
        self.step()
        self.step(ticks=700)
        self.assertEqual(self.a.stage,'explore')
        self.assertGreater(self.a.ready['hunt'],700)
        self.assertEqual(self.a.skills['hunt'].status,Status.FAILED)
        self.assertIsNone(self.a.lock)

    def test_live_hunt_extension_still_yields_to_return(self):
        self.prey.candidates.return_value = self.animal
        self.step(ticks=7000)
        self.step()
        self.step(ticks=7606)
        self.step(ticks=7608)
        self.assertEqual(self.a.stage,'hunt')
        self.assertEqual(self.a.skills['hunt'].deadline,7708)
        self.step(ticks=8000)
        self.assertEqual(self.a.stage,'shelter')
        self.assertIsNone(self.a.lock)

    def test_no_new_pursuit_in_final_window(self):
        self.prey.candidates.return_value = self.animal
        self.step(ticks=7900)
        self.assertEqual(self.a.stage,'shelter')
        self.prey.candidates.assert_not_called()

    def test_short_ore_gap_requires_rock_and_unchanged_position(self):
        rock = np.full_like(self.pov,120)
        rock[::3] = 70
        mineral = self.a.skills['mine']
        self.s.update(hand='wooden_pickaxe')
        mineral.start(self.s)
        self.assertFalse(mineral.aligned_rock(rock,self.s))
        self.minerals.return_value = [('coal_ore',(288,192,416,320),.9)]
        self.assertEqual(mineral.step(rock,self.s).action,'turn_right')
        self.minerals.return_value = []
        self.s.update(yaw=15,ticks=8)
        self.assertEqual(mineral.step(rock,self.s).action,'chop')
        self.assertFalse(mineral.aligned_rock(self.pov,self.s))
        self.assertFalse(mineral.aligned_rock(rock,dict(self.s,x=2)))
        self.assertFalse(mineral.aligned_rock(rock,dict(self.s,ticks=24)))

    def test_priority_eat_and_return(self):
        self.minerals.return_value = self.ore
        self.step()
        self.step()
        self.assertEqual(self.step(food=16,meat=1),'equip_meat')
        self.assertEqual(self.a.skills['mine'].status,Status.INTERRUPTED)
        self.assertEqual(self.step(hand='beef',beef=1),'eat')
        self.step(food=19,meat=0,ticks=8000)
        self.assertEqual(self.a.stage,'shelter')
        self.assertEqual(self.a.skills['eat'].status,Status.SUCCESS)

    def test_all_stride_proposals_checked(self):
        self.a.sensor.return_value = Terrain(path=True)
        for name in self.a.skills:
            with self.subTest(name=name):
                self.a.reset()
                self.a._start_skill(name, self.s, 'test')
                skill = self.a.skills[name]
                skill.step = Mock(return_value=Proposal('forward_jump','approach'))
                self.assertTrue(self.step().startswith('turn'))
                self.assertIsNone(self.a.motion_policy.origin)
        self.assertEqual(self.a.sensor.call_count,len(self.a.skills))

    def test_hot_interrupts_mine_and_no_stale_swing(self):
        self.minerals.return_value = self.ore
        self.step(hand='wooden_pickaxe')
        self.assertEqual(self.step(),'chop')
        self.a.sensor.return_value = Terrain(hot=True)
        self.assertTrue(self.step().startswith('turn'))
        self.assertEqual(self.a.stage,'rescue')
        self.a.sensor.return_value = Terrain()
        self.assertEqual(self.step(),'forward')
        self.a.sensor.return_value = Terrain(path=True)
        self.assertTrue(self.step().startswith('turn'))

    def test_blocked_pickup_does_not_continue_after_turn(self):
        self.minerals.return_value = self.ore
        self.step(hand='wooden_pickaxe')
        self.step()
        self.step()
        self.a.sensor.return_value = Terrain(open_below=True)
        self.step()
        self.assertEqual(self.a.skills['mine'].pick.elapsed,0)
        self.assertEqual(self.a.skills['mine'].status,Status.BLOCKED)
        self.step()
        self.assertEqual(self.a.stage,'explore')

    def test_pickup_allows_one_landing_sample(self):
        self.minerals.return_value = self.ore
        self.step(hand='wooden_pickaxe')
        self.step()
        self.step()
        for i in range(3):
            self.step(z=i+1)
        self.step(z=4)
        self.assertEqual(self.a.phase,'verify_pickup')
        self.step(z=4)
        self.assertEqual(self.a.skills['mine'].status,Status.FAILED)
        self.assertEqual(self.a.events[-1][-1],'pickup_timeout')

    def test_coal_arriving_on_landing_has_priority_over_new_targets(self):
        self.minerals.return_value = self.ore
        self.step(hand='wooden_pickaxe')
        self.step()
        self.step()
        for i in range(3):
            self.step(z=i+1)
        self.step(z=4)
        self.assertEqual(self.a.phase,'verify_pickup')
        self.prey.candidates.return_value = self.animal
        self.assertEqual(self.step(coal=1,stick=1),'craft_torch')
        self.assertEqual(self.a.stage,'mine')

    def test_vertical_shelter_only_on_dry_ground(self):
        self.step(ticks=8000,pitch=75,hand='wooden_pickaxe')
        self.assertEqual(self.step(),'dig_down')
        self.a.sensor.return_value = Terrain(open_below=True)
        self.assertNotEqual(self.step(),'dig_down')
        self.assertIsNone(self.a.skills['shelter'].controller.shaft)

    def test_three_blocked_swings_release(self):
        self.minerals.return_value = self.ore
        self.step(hand='wooden_pickaxe')
        self.a.sensor.return_value = Terrain(path=True)
        for _ in range(3):
            self.assertNotEqual(self.step(),'chop')
        self.assertEqual(self.a.skills['mine'].status,Status.BLOCKED)
        self.assertEqual(self.a.skills['mine'].swings,0)

    def test_new_episode_clears_locks_and_schedule(self):
        self.prey.candidates.return_value = self.animal
        self.step()
        self.step()
        self.a.reset()
        self.assertIsNone(self.a.lock)
        self.assertFalse(self.a.events)
        self.assertFalse(self.a.skills['explore'].last)
        self.assertEqual(self.a.ready['hunt'],0)
        self.assertIsNone(self.a.prey.last)

    def test_air_interrupts_queued_chop(self):
        env = MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(env.close)
        view = AgentEnvView(env)
        obs = env.reset()
        obs['pov'] = self.pov
        obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        obs['equipped_items']['mainhand']['type'] = 'wooden_pickaxe'
        obs['location_stats'].update(pitch=0.,yaw=0.,ypos=64.)
        self.minerals.return_value = self.ore
        for _ in range(9):
            cmd = self.a(obs,view)
        self.assertTrue(cmd['attack'])
        self.assertEqual(len(self.a.queue),47)
        obs['life_stats']['air'] = 280
        cmd = self.a(obs,view)
        self.assertFalse(cmd['attack'])
        self.assertEqual(self.a.stage,'rescue')
        self.assertEqual(self.a.mem.ticks-len(self.a.queue),10)

    def test_cuda_only_optional_models(self):
        with self.assertRaises(ValueError):
            build_unified(sam=True)
