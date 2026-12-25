"""Mining controller tests use only the standard public state."""
import unittest

import numpy as np

from mc_rl.features import snapshot
from mc_rl.macros import action_mask, MACRO_INDEX
from mc_rl.mining import Mining, mineral_boxes
from mc_rl.wood_runs import sources


class MiningTests(unittest.TestCase):
    def setUp(self):
        self.agent = Mining(None)
        self.pov = np.full((128, 128, 3), (80, 122, 63), dtype=np.uint8)
        self.s = snapshot({})
        self.s.update(x=.5, y=70, z=.5, wooden_pickaxe=1, stick=1, hand='wooden_pickaxe')

    def step(self, **kw):
        self.s.update(kw)
        name = self.agent.choose({'pov': self.pov}, self.s)
        self.assertTrue(action_mask(self.s)[MACRO_INDEX[name]])
        self.s['ticks'] += 8
        return name

    def test_visual_patches(self):
        self.assertFalse(mineral_boxes(self.pov))
        rng = np.random.default_rng(11)
        self.pov[32:96,32:96] = rng.integers(80,100,(64,64,1))
        self.assertEqual({b[0] for b in mineral_boxes(self.pov)}, {'stone'})
        self.pov[61:66,60:66] = 25
        self.assertIn('coal_ore', {b[0] for b in mineral_boxes(self.pov)})

    def test_coal_before_pickaxe_replacement(self):
        self.assertEqual(self.step(hand='wooden_sword'), 'equip_pickaxe')
        self.assertEqual(self.step(wooden_pickaxe=0, coal=1, hand='air'), 'craft_torch')
        self.assertEqual(self.step(coal=0, torch=4), 'place_torch')
        self.assertEqual(self.step(torch=4), 'turn_right_big')
        self.assertFalse(self.agent.lit)
        self.assertEqual(self.step(), 'place_torch')
        self.step(torch=3)
        self.assertTrue(self.agent.lit)
        self.agent.reset()
        self.assertFalse(self.agent.lit)
        self.assertIsNone(self.agent.start_y)
        self.assertFalse(self.agent.reason)

    def test_missing_stick(self):
        self.assertEqual(self.step(coal=1, stick=0, log=1), 'craft_planks')
        self.assertEqual(self.step(log=0, planks=4), 'craft_stick')
        self.assertEqual(self.step(planks=2, stick=4), 'craft_torch')

    def test_air_interrupts_craft_and_cancels_pending_motion(self):
        self.agent.queue_mine = ['forward']
        self.assertEqual(self.step(air=260, coal=1), 'forward_jump')
        self.assertFalse(self.agent.queue_mine)

    def test_liquid_interrupts_cut(self):
        for color in [(33,60,187), (238,89,5)]:
            self.pov[:] = color
            self.agent.queue_mine = [0, 'forward']
            self.assertIn(self.step(), ('turn_left_big', 'turn_right_big'))
            self.assertFalse(self.agent.queue_mine)

    def test_detector_injection_and_target_lost(self):
        self.agent.minerals = lambda p: [('coal_ore',(80,48,112,80),.9)]
        self.assertEqual(self.step(), 'turn_right')
        self.agent.minerals = lambda p: [('coal_ore',(48,48,80,80),.9)]
        self.assertEqual(self.step(), 'chop')
        self.agent.minerals = lambda p: []
        self.assertEqual(self.step(), 'forward')
        self.assertIsNone(self.agent.candidate)
        self.assertEqual(self.step(), 'turn_right_big')

    def test_stairs_and_no_progress_turn(self):
        for _ in range(6):
            self.assertEqual(self.step(), 'turn_right_big')
        self.assertEqual(self.step(), 'look_down')
        self.assertEqual(self.step(pitch=60), 'chop')
        self.assertEqual(self.step(), 'forward')
        self.assertEqual(self.step(ticks=800), 'turn_right_big')
        self.assertEqual(self.agent.phase, 'reroute')

    def test_low_health_stop(self):
        self.assertEqual(self.step(life=10), 'sneak')
        self.assertEqual(self.agent.reason, 'low_health')

    def test_bounded_placement(self):
        for _ in range(12):
            self.step(torch=4)
        self.assertEqual(self.agent.reason, 'placement_failed')
        self.assertFalse(self.agent.lit)

    def test_repeated_hazard_cancels_search(self):
        self.pov[:] = [33,60,187]
        for _ in range(12):
            self.step()
        self.assertEqual(self.agent.reason, 'no_safe_route')

    def test_target_pitch_is_preserved(self):
        self.agent.minerals = lambda p: [('coal_ore',(48,80,80,112),.9)]
        self.assertEqual(self.step(), 'look_down')
        self.agent.minerals = lambda p: [('coal_ore',(48,48,80,80),.9)]
        self.assertEqual(self.step(pitch=15), 'chop')

    def test_fingerprint_includes_actual_detector(self):
        files = [p.name for p in sources('control_mine')]
        self.assertIn('trunk.torchscript', files)
        self.assertNotIn('last.pt', files)
        self.assertNotIn('mining.py', [p.name for p in sources('control_day_guard')])


class HoldTests(unittest.TestCase):
    def setUp(self):
        from mc_rl.mining_hold import HoldMining
        self.agent = HoldMining(None, lambda p: [('coal_ore', (40,40,88,88), .9)])
        self.pov = np.full((128,128,3), (105,105,105), dtype=np.uint8)
        self.s = snapshot({})
        self.s.update(wooden_pickaxe=1, hand='wooden_pickaxe', stick=1)

    def step(self, **kw):
        self.s.update(kw)
        return self.agent.choose({'pov':self.pov}, self.s)

    def test_hold_and_pickup(self):
        self.assertEqual(self.step(), 'chop')
        self.assertEqual(self.step(), 'chop')
        self.assertEqual(self.step(), 'forward_jump')
        self.assertEqual(self.step(coal=1), 'craft_torch')
        self.assertFalse(self.agent.follow)

    def test_no_follow_in_water(self):
        self.step()
        self.assertEqual(self.step(air=260), 'forward_jump')
        self.assertFalse(self.agent.follow)

    def test_interrupt_on_exposed_edge(self):
        self.step()
        self.pov[:] = (117,133,160)
        self.assertEqual(self.step(pitch=30), 'sneak')
        self.assertEqual(self.agent.reason, 'unseen_floor')
        self.assertFalse(self.agent.follow)
        self.agent.reset()
        self.assertFalse(self.agent.reason)

    def test_bank_visible_above_crosshair(self):
        self.step()
        self.pov[:24, :64] = (52,72,167)
        turn = self.step(pitch=60)
        self.assertEqual(turn, 'turn_right_big')
        self.assertFalse(self.agent.follow)
        self.pov[:24] = (105,105,105)
        self.pov[:24,64:] = (52,72,167)
        self.assertEqual(self.step(pitch=60), turn)
        self.assertEqual(self.agent.phase, 'bank')

    def test_pale_sky_is_not_a_river(self):
        self.step()
        self.pov[:16] = (115, 134, 168)
        self.assertEqual(self.step(pitch=60), 'chop')
        self.assertFalse(self.agent.bank_turn)
