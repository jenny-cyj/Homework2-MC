"""Local P5 invariants. No MineRL client or CUDA is needed."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from mc_rl.p5_navigation import Navigator, bearing, dirt, bark
from mc_rl.p5_policy import Actor, command, encode
from scripts.train_p5 import Batch


class TestP5(unittest.TestCase):
    def test_bearing(self):
        self.assertAlmostEqual(bearing(0), -65)
        self.assertEqual(bearing(0.5), 0)
        self.assertAlmostEqual(bearing(1), 65)

    def test_reject_dirt(self):
        a = np.full((512, 512, 3), [106, 74, 52], dtype=np.uint8)
        self.assertTrue(dirt(a))
        self.assertFalse(bark(a))
        a[:, ::2] = [80, 62, 36]
        a[:, 1::2] = [50, 40, 21]
        self.assertFalse(dirt(a))
        self.assertTrue(bark(a))

    def test_actor(self):
        actor = Actor()
        x = torch.zeros(2, 13)
        x[0, 9] = 1
        logits, vs = actor(x)
        self.assertTrue(torch.all(logits[0, 6:9] < -1e7))
        self.assertTrue(torch.all(logits[1, 6:9] > -1e7))
        self.assertEqual(tuple(vs.shape), (2,))
        np.testing.assert_allclose(
            torch.jit.script(actor)(x)[0].detach(), logits.detach()
        )

    def test_symmetry(self):
        x = encode(-40, 2, True, False, 0.3, False, False, 0, -12, 0)
        np.testing.assert_allclose(
            x, encode(40, 2, True, False, 0.3, False, False, 0, 12, 0)
        )
        agent = SimpleNamespace(
            t=16,
            last_seen=16,
            last_turn=0,
            jumps=0,
            trace={},
            actor=lambda x: (torch.eye(15)[11:12], None),
        )
        self.assertEqual(
            command(agent, -40, 2, "yolo", True, False, False, 0.3),
            (["forward", "right"], -24),
        )
        self.assertEqual(
            command(agent, 40, 2, "yolo", True, False, False, 0.3),
            (["forward", "left"], 24),
        )

    def test_batch(self):
        torch.set_num_threads(1)
        env = Batch(16, 72, True)
        for i in range(35):
            x = env.obs()
            self.assertEqual(x.shape, (16, 13))
            self.assertTrue(torch.isfinite(x).all())
            _, _, stats = env.step_env(np.arange(16) % 15)
            np.testing.assert_array_equal(stats, env.events.sum(0))

    def setUp(self):
        torch.set_num_threads(1)
        self.pov = np.zeros((512, 512, 3), np.uint8)
        self.s = dict(
            x=0.0, y=74.0, z=0.0, yaw=0.0, pitch=0.0, air=300, hand="wooden_pickaxe"
        )
        self.nav = Navigator("coal", "rule", None)

    def decide(self, t, risk=("caution", "height")):
        self.nav.t = t
        self.s["ticks"] = t
        terrain = SimpleNamespace(mode="dry", clearer="left")
        with patch("mc_rl.p5_navigation.observe", return_value=terrain):
            with patch("mc_rl.p5_navigation.grade", return_value=risk):
                self.nav.plan(self.pov, self.s)
        return self.nav.trace["phase"]

    def test_cue_budget(self):
        with patch(
            "mc_rl.p5_navigation.observe_with_far",
            return_value=("natural", dict(point=[256, 256])),
        ):
            phases = [self.decide(i) for i in range(0, 24, 4)]
            self.assertEqual(phases[:3], ["verify"] * 3)
            self.assertEqual(phases[3:], ["scan"] * 3)
            self.assertIsNone(self.nav.heading)
            self.assertEqual(self.nav.cut, -1)

    def test_zoom_cannot_cut(self):
        self.nav.find = lambda p, s: ([0.5, 0.5, 0.35, 0.35], "zoom")
        self.assertEqual(self.decide(12), "relock")
        self.assertEqual(self.decide(16), "relock")
        self.assertNotIn("attack", self.nav.stride)

    def test_dynamic_reentry_after_missing(self):
        self.nav.find = lambda p, s: (None, "missing")
        self.assertEqual(self.decide(0), "scan")
        self.nav.find = lambda p, s: ([0.5, 0.5, 0.29, 0.35], "ore")
        self.assertEqual(self.decide(12), "approach")
        self.assertEqual(self.decide(16), "cut")
        self.assertEqual(self.nav.stride, ["attack"])
        self.assertEqual(self.decide(20, ("emergency", "lava")), "avoid")
        self.assertNotIn("attack", self.nav.stride)
        self.assertEqual(self.nav.cut, -1)

    def test_air_and_blind(self):
        self.nav.brake = 0
        self.s["pitch"] = -24
        self.nav.find = lambda p, s: (None, "missing")
        self.assertEqual(self.decide(4, ("block", "blind")), "level")
        self.assertNotIn("forward", self.nav.stride)
        self.s["air"] = 298
        self.assertEqual(self.decide(8), "swim")
        self.assertIn("jump", self.nav.stride)

    def test_collect_around_blocked_stump(self):
        self.nav.wood = True
        self.nav.cut = 0
        self.nav.coast = True
        self.nav.rounding = 0
        self.assertEqual(self.decide(68), "wait_drop")
        self.assertEqual(self.decide(76), "around")
        self.assertEqual(self.nav.stride, ["right"])
        self.assertEqual(self.decide(84), "around")
        self.assertEqual(self.nav.stride, ["forward"])
        self.assertEqual(self.decide(92), "around")
        self.assertEqual(self.nav.stride, ["left"])
        self.assertEqual(self.decide(96, ("block", "water")), "avoid")
        self.assertEqual(self.nav.stride, [])

    def test_spruce_under_leaves(self):
        from mc_rl.p5_navigation import short_spruce

        self.pov[258:282, 249:265] = [27, 17, 8]
        self.assertFalse(list(short_spruce(self.pov)))
        self.pov[228:258, 235:278] = [14, 26, 15]
        matches = list(short_spruce(self.pov))
        self.assertEqual(len(matches), 1)
        self.assertAlmostEqual(matches[0][0], 257 / 512)

    def test_center_needs_raw_and_continuity(self):
        from mc_rl.p5_navigation import coal_center

        self.pov[:] = 90
        self.assertFalse(coal_center(self.pov))
        for y in [239, 247, 259, 268]:
            for x in [240, 260]:
                self.pov[y : y + 5, x : x + 5] = 30
        self.assertTrue(coal_center(self.pov))
        n = self.nav
        n.t = 24
        n.goal_kind = "ore"
        n.last_seen = 20
        n.travel = 3.1
        n.hits = 3
        n.heading = 0.0
        with patch("mc_rl.p5_navigation.observe_with_far", return_value=("none", None)):
            self.assertEqual(n.find(self.pov, self.s), (None, "missing"))
        raw = ("raw", [("coal_ore", (283, 173, 353, 243), 1.03)])
        with patch("mc_rl.p5_navigation.observe_with_far", return_value=raw):
            self.assertEqual(n.find(self.pov, self.s)[0][0], 0.5)
            n.last_seen = 4
            self.assertNotEqual(n.find(self.pov, self.s)[0][0], 0.5)

    def test_vine_pickup_takes_a_step_even_if_box_is_wide(self):
        self.nav.wood = True
        self.nav.goal_kind = "vine"
        self.nav.cut = 0
        self.nav.range = 0.95
        self.assertEqual(self.decide(0), "cut")
        self.assertEqual(self.decide(76), "pickup")
        self.assertEqual(self.nav.stride, ["forward"])
        self.assertEqual(self.decide(80, ("emergency", "lava")), "avoid")
        self.assertEqual(self.nav.stride, [])

    def test_ore_brake_at_angle_is_not_attack_permission(self):
        self.nav.find = lambda p, s: ([0.55, 0.5, 0.18, 0.16], "ore")
        self.assertEqual(self.decide(12), "approach")
        self.s["x"] = 0.8
        self.assertEqual(self.decide(16), "approach")
        self.s["x"] = 1.6
        self.assertEqual(self.decide(20), "align")
        self.assertFalse(self.nav.stride)
        self.nav.find = lambda p, s: (None, "missing")
        self.assertEqual(self.decide(24), "relock")
        self.assertNotIn("attack", self.nav.stride)

    def test_foliage_alone_does_not_confirm_jungle_trunk(self):
        from mc_rl.p5_navigation import jungle_bark

        self.pov[:] = [20, 60, 15]
        self.assertFalse(list(jungle_bark(self.pov)))
        self.pov[145:321, 218:290] = [88, 70, 24]
        self.pov[146:321:2, 218:290] = [49, 39, 14]
        self.pov[145:321, 230:240] = [20, 60, 15]
        self.assertEqual(len(list(jungle_bark(self.pov))), 1)
