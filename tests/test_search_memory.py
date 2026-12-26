import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.features import snapshot
from mc_rl.search_memory import SearchDay, SearchMemory, crown, heading
from mc_rl.terrain_observation import Terrain
from mc_rl.unified import build_unified


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((512, 512, 3), 100, np.uint8)
        self.s = dict(snapshot({}), ticks=0, y=64, failed_places=0)
        self.m = SearchMemory()
        self.box = (0.5, 0.5, 0.12, 0.18, 0.85)

    def plan(self, kind="wood", level="clear", **changes):
        self.s.update(changes)
        p = self.m.plan(kind, self.s, self.rgb, level, {})
        self.s["ticks"] += 8
        return p

    def test_scan_then_walk(self):
        for yaw in [0, 60, 120, 180, 240]:
            self.assertEqual(self.plan(yaw=yaw).phase, "scan")
        self.assertEqual(self.plan(yaw=300).phase, "relocate")
        self.assertEqual(self.plan(yaw=300, x=1).phase, "relocate")
        self.assertEqual(self.plan(yaw=300, x=23).phase, "scan")

    def test_recheck_expires_and_never_attacks(self):
        self.s["yaw"] = 179
        self.m.remember("mine", self.s, self.box)
        self.s.update(yaw=-179, ticks=8)
        self.assertEqual(self.m.recheck("mine", self.s).action, "noop")
        self.s["ticks"] = 16
        self.assertEqual(self.m.recheck("mine", self.s).action, "turn_right")
        self.s["ticks"] = 24
        self.assertIsNone(self.m.recheck("mine", self.s))
        self.assertTrue(self.m.blocked("mine", self.s, -177))
        self.assertFalse(self.m.blocked("wood", self.s, -177))
        self.assertFalse(self.m.blocked("mine", dict(self.s, x=20), 179))
        self.assertFalse(self.m.blocked("mine", dict(self.s, ticks=230), 179))

    def test_fresh_box_and_displacement(self):
        self.m.remember("hunt", self.s, self.box)
        self.assertIsNone(self.m.recheck("hunt", dict(self.s, ticks=53)))
        self.assertIsNone(self.m.recheck("hunt", dict(self.s, x=6)))
        self.assertIsNotNone(self.m.recheck("hunt", dict(self.s, ticks=8)))
        self.m.remember("hunt", dict(self.s, ticks=16), self.box)
        self.assertEqual(self.m.tries["hunt"], 0)

    def test_crown_and_terrace(self):
        self.assertIsNone(crown(self.rgb))
        self.rgb[168:217, 225:288] = (45, 83, 28)
        self.assertLess(abs(heading(self.s, crown(self.rgb))), 2)
        self.assertEqual(self.plan().phase, "viewpoint")
        self.assertEqual(self.plan(y=65.8, z=3.5).phase, "viewpoint")
        self.assertFalse(self.m.blocked("wood", self.s, 0))
        self.assertNotIn(
            self.plan(level="block").action, ["forward", "forward_jump", "chop"]
        )

    def test_static_view_cycle_has_an_exit(self):
        self.rgb[160:215, 320:385] = (40, 90, 29)
        actions = [self.plan(yaw=(i % 2) * 60).action for i in range(9)]
        self.assertIn("forward_jump", actions)

    def test_no_implicit_u1(self):
        with self.assertRaises(ValueError):
            build_unified(search_memory=True)

    def agent(self):
        trunk, prey = Mock(), Mock()
        trunk.candidates.return_value = []
        prey.candidates.return_value = []
        a = SearchDay(trunk, prey, Mock(return_value=[]))
        a.sensor = Mock(return_value=Terrain())
        return a

    def test_safety_and_episode_reset(self):
        a = self.agent()
        a.choose({"pov": self.rgb}, self.s)
        self.assertTrue(a.search.views)
        a.sensor.return_value = Terrain(hot=True)
        action = a.choose({"pov": self.rgb}, dict(self.s, ticks=8))
        self.assertEqual(a.stage, "rescue")
        self.assertFalse(a.search.views)
        self.assertNotIn(action, ["attack", "chop", "forward", "forward_jump"])
        a.search.remember("mine", self.s, self.box)
        a.reset()
        self.assertFalse(a.search.last)

    def test_short_tree_gap(self):
        a = self.agent()
        a.skills["wood"].controller.vision.candidates.side_effect = [
            [self.box],
            [],
            [self.box],
        ]
        for t in (0, 8, 16):
            action = a.choose({"pov": self.rgb}, dict(self.s, ticks=t))
            if t == 8:
                self.assertEqual((a.phase, action), ("local_check", "noop"))
        self.assertEqual(a.search.tries["wood"], 0)
        self.assertEqual(a.phase, "approach")

    def test_confirmation_and_shelter_preempt(self):
        a = self.agent()
        a.skills["explore"].minerals.return_value = [
            ("coal_ore", (220, 220, 290, 290), 0.9)
        ]
        s = dict(self.s, wooden_sword=1, wooden_pickaxe=1)
        self.assertEqual(a.choose({"pov": self.rgb}, s), "noop")
        self.assertEqual(a.phase, "confirm")
        a.choose({"pov": self.rgb}, dict(s, ticks=8))
        self.assertEqual(a.active, "mine")
        a.choose({"pov": self.rgb}, dict(s, ticks=16, life=8))
        self.assertEqual(a.active, "shelter")

    def test_alternating_edges_keep_recent_trunk(self):
        from mc_rl.unified_skills import Proposal

        a = self.agent()
        c = a.skills["wood"]
        c.step = Mock(
            return_value=Proposal("forward", "approach", (0.86, 0.5, 0.11, 0.2, 0.9))
        )
        a.search.remember("wood", self.s, (0.20, 0.5, 0.12, 0.2, 0.9))
        a.choose({"pov": self.rgb}, dict(self.s, ticks=8))
        self.assertEqual(a.phase, "local_check")
        self.assertEqual(a.nav_log["search"]["reason"], "switch")
        self.assertIsNone(a.target)
        self.assertLess(a.search.last["wood"].yaw, 0)

    def test_ground_fragment_cannot_replace_crown(self):
        from mc_rl.unified_skills import Proposal

        a = self.agent()
        self.rgb[165:226, 210:302] = (41, 79, 29)
        self.assertEqual(a.choose({"pov": self.rgb}, self.s), "forward_jump")
        a.skills["wood"].step = Mock(
            return_value=Proposal(
                "forward", "approach", (0.5, 0.94, 0.075, 0.112, 0.58)
            )
        )
        a.choose({"pov": self.rgb}, dict(self.s, ticks=8))
        self.assertEqual(a.phase, "viewpoint")
        self.assertNotIn("wood", a.search.last)

    def test_one_frame_mine_does_not_authorize_movement(self):
        a = self.agent()
        a.skills["explore"].minerals.side_effect = [
            [("coal_ore", (210, 190, 305, 305), 0.9)],
            [],
            [],
        ]
        s = dict(self.s, wooden_sword=1, wooden_pickaxe=1)
        for t in (0, 8):
            self.assertEqual(a.choose({"pov": self.rgb}, dict(s, ticks=t)), "noop")
        self.assertEqual(a.phase, "local_check")
        a.choose({"pov": self.rgb}, dict(s, ticks=16))
        self.assertEqual((a.active, a.phase), ("explore", "scan"))

    def test_only_new_search_mode_is_opt_in(self):
        from unittest.mock import patch

        with patch("mc_rl.unified.DayVision"):
            self.assertFalse(hasattr(build_unified(dynamic=True), "search"))
            self.assertIsInstance(
                build_unified(dynamic=True, search_memory=True), SearchDay
            )

    def test_foliage_after_missing_trunk(self):
        for x, expected in [(256, "viewpoint"), (115, "local_check")]:
            a = self.agent()
            rgb = self.rgb.copy()
            rgb[168:216, x - 30 : x + 30] = (45, 83, 28)
            a.skills["wood"].controller.vision.candidates.side_effect = [
                [self.box],
                [],
                [],
            ]
            for t in (0, 8, 16):
                a.choose({"pov": rgb}, dict(self.s, ticks=t))
                if t == 8:
                    self.assertEqual(a.phase, "local_check")
            self.assertEqual(a.phase, expected)
            self.assertIsNone(a.target)

    def test_steady_only_while_recent_and_visually_supported(self):
        from mc_rl.search_memory import View

        self.rgb[160:214, 255:315] = (45, 83, 28)
        self.m.recovered = View.here(self.s)
        self.assertEqual(self.plan().phase, "viewpoint")
        self.assertEqual(self.plan(ticks=72).phase, "check_crown")
        self.m.recovered = View.here(self.s)
        self.rgb.fill(100)
        self.assertEqual(self.plan().phase, "scan")
        self.m.remember("wood", self.s, self.box)
        self.assertIsNone(self.m.recovered)

    def test_competing_canopies_leave_wood_search_with_u2(self):
        a = self.agent()
        self.rgb[160:214, 98:164] = (45, 83, 28)
        self.rgb[160:214, 348:414] = (45, 83, 28)
        a.choose({"pov": self.rgb}, self.s)
        self.assertTrue(a.search.wood_fallback)
        self.assertFalse(a.search.views)
        self.rgb.fill(100)
        a.choose({"pov": self.rgb}, dict(self.s, ticks=8))
        self.assertEqual(a.nav_log["search"]["reason"], "wood_fallback")
        self.assertFalse(a.search.views)
        a.reset()
        self.assertFalse(a.search.wood_fallback)

    def test_local_oscillation_falls_back_only_near_same_spot(self):
        from mc_rl.search_memory import View

        for x, fallback in [(0, True), (4, False)]:
            a = self.agent()
            a.search.local_views.extend([View.here(self.s)] * 4)
            a.choose({"pov": self.rgb}, dict(self.s, ticks=48, x=x))
            self.assertEqual(a.search.wood_fallback, fallback)
