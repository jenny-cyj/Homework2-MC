import unittest
import numpy as np
from collections import defaultdict
from mc_rl.field_expert import FieldExpert
from mc_rl.tasks import get_task
from mc_rl.privileged import GRID_CELLS,grid_index


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.e = FieldExpert()
        self.e.reset(get_task('hunt'))
        self.s = defaultdict(float,x=.5,y=64,z=.5,air=300,life=20,food=20,hand='wooden_sword',wooden_sword=1)
        self.grid = np.ones(GRID_CELLS, np.int8)
        for i in range(-10,11):
            for j in range(-10,11):
                self.grid[grid_index(i,-1,j)] = 4

    def test_sprint_turn_before_wall(self):
        self.assertEqual(self.e.sprint_jump(self.s,dict(grid=self.grid)), 'sprint_jump')
        for y in (0,1,2):
            self.grid[grid_index(0,y,2)]=5
        self.assertIn(self.e.sprint_jump(self.s,dict(grid=self.grid)), ('turn_left_big','turn_right_big'))

    def test_unreachable_animal(self):
        high=dict(name='Cow',dx=0,dy=6,dz=2)
        self.assertNotEqual(self.e.hunt(self.s,dict(entities=[high])), 'attack')
        seen=dict(hit='entity',type='Cow',distance=2)
        self.assertEqual(self.e.hunt(self.s,dict(ray=seen)), 'attack')

    def test_stop_chasing_across_hazard(self):
        self.grid[grid_index(0,-1,2)]=7
        priv=dict(grid=self.grid,entities=[dict(name='Cow',dx=0,dy=0,dz=6)])
        self.assertIn(self.e.hunt(self.s,priv),('turn_right_big','turn_left_big'))
        self.assertGreater(self.e.detour,0)

    def test_eat_before_detour(self):
        self.e.reset(get_task('eat'))
        self.s.update(food=18,meat=1,beef=1)
        self.e.detour=4
        self.assertEqual(self.e.act(self.s,{},None,None),'equip_meat')
        self.s['hand']='beef'
        self.assertEqual(self.e.act(self.s,{},None,None),'eat')

    def test_no_need_to_replace_broken_tool_for_torch(self):
        self.e.reset(get_task('torch'))
        self.s.update(wooden_pickaxe=0, stick=6, coal=1, hand='air')
        self.assertEqual(self.e.act(self.s,{},None,None),'craft_torch')
        self.s.update(coal=0,torch=4)
        self.assertEqual(self.e.act(self.s,{},None,None),'place_torch')

    def test_dont_dig_into_visible_cavity(self):
        self.e.reset(get_task('torch'))
        self.grid[grid_index(0,-2,0)] = 1
        self.grid[grid_index(0,-3,0)] = 1
        self.assertNotEqual(self.e.next_dig(self.s,dict(grid=self.grid)), 'dig_down')

    def test_survival_does_not_repeat_failed_sword_until_dusk(self):
        from types import SimpleNamespace
        tracker = SimpleNamespace(collected={'log': 3}, events={'table_placed': 1})
        self.s.update(wooden_sword=0, hand='air', planks=6, stick=4, table_near=1)
        self.e.reset(get_task('nightfall'))
        actions = [self.e.get_sword(self.s, {}, tracker) for _ in range(10)]
        self.assertEqual(actions.count('craft_sword'), 3)
        self.e.reset(get_task('survive_day'))
        self.assertEqual(self.e.get_sword(self.s, {}, tracker), 'craft_sword')
