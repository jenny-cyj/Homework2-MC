"""Safety and action contracts. Uses the public observation layout and no game server."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mc_rl.day_navigation import Step
from mc_rl.features import snapshot
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.p6_bore import Bore
from mc_rl.p67_agent import DEFAULT
from mc_rl.p67_control import BoreRetry, ControlDay
from mc_rl.p67_precision import FineCollector, GuardedHunt, bad_landing
from mc_rl.terrain_observation import Terrain
from survive_day.eval import AgentEnvView


def state(**kw):
    s = snapshot({})
    s.update(
        x=0.5,
        z=0.5,
        y=64,
        pitch=8,
        yaw=0,
        ticks=100,
        damage_recent=0,
        wooden_pickaxe=1,
        hand="wooden_pickaxe",
        sealed=0,
        meat=0,
        furnace_near=False,
    )
    return dict(s, **kw)


def frame():
    img = np.full((512, 512, 3), (59, 114, 50), dtype=np.uint8)
    img[:, ::8, 0] += 16
    return img


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.day = ControlDay(None, None, None, bore=Bore)
        self.addCleanup(self.day.close)
        self.rgb = frame()
        self.entry = state()
        self.day._begin("bore", self.entry)
        self.child = self.day._child("bore")
        self.child.last_y = 64
        self.landing = state(y=62, ticks=185)
        self.day.last_state = self.landing

    def test_no_change_to_default_and_reset(self):
        self.assertEqual(DEFAULT["day"], "u3")
        a = self.day
        a._retry_stop(self.landing, self.child, "drop")
        a.probe_used = True
        a.after_entry = a.empty_coal = 390
        a.reset()
        self.assertFalse(
            a.probe_used or a.bank_used or a.retried or a.after_entry or a.empty_coal
        )
        self.assertIsNone(a.retry)
        self.assertIsNone(a.bore_entry)
        self.assertEqual(a.trace, {})

    def test_actual_stop_is_intercepted_before_post_bore(self):
        a = self.day
        child = self.child
        child.origin = self.entry.copy()
        child.yaw = 0
        child.todo.append(("face", 0))
        env = SimpleNamespace(action_space=SimpleNamespace(no_op=dict), action_repeat=1)
        obs = dict(
            pov=self.rgb, location_stats={"ypos": 62}, inventory={"wooden_pickaxe": 1}
        )
        cmd = a._skill(obs, env, self.landing)
        self.assertEqual(cmd, {"sneak": 1})
        self.assertFalse(a.post_bore)
        self.assertEqual(a.active, "bore")
        self.assertEqual(a.trace["retry_reason"], "drop")
        self.assertNotIn("stop", a.trace)
        self.assertTrue(a.bank_used)
        limit = a.request_limit
        for tick in range(186, 194):
            s = dict(self.landing, ticks=tick)
            cmd = a._resume_bore(obs, s)
            self.assertEqual(cmd, {"sneak": 1})
            self.assertEqual(a.start_tick, 100)
            self.assertEqual(a.request_limit, limit)
            if tick < 193:
                self.assertIsNotNone(a.retry)
        self.assertIsNone(a.retry)
        self.assertEqual(child.limit, limit - 94)
        self.assertEqual(child.origin["y"], 64)
        self.assertFalse(child.todo)
        self.assertFalse(a.stone_only)
        self.assertFalse(a._retry_stop(s, child, "drop"))

    def test_same_budget_and_only_portable_meal_switches_to_stone(self):
        a = self.day
        self.assertTrue(a._retry_stop(self.landing, self.child, "drop"))
        meal = dict(self.landing, meat=1, raw_meat=1, crafting_table=1, planks=1)
        self.assertEqual(a._retry_goal(meal), "stone")
        for change in (
            dict(planks=0),
            dict(crafting_table=0, table_near=True),
            dict(cobblestone=8),
            dict(cooked=1),
            dict(furnace=1),
            dict(furnace_near=True),
            dict(raw_meat=0),
        ):
            self.assertEqual(a._retry_goal(dict(meal, **change)), "bore", change)
        for tick in range(186, 194):
            a._resume_bore({"pov": self.rgb}, dict(meal, ticks=tick))
        self.assertTrue(a.stone_only)
        self.assertEqual(a.trace["remaining"], a.request_limit - 94)

    def test_requires_both_heights_and_a_safe_landing(self):
        a = self.day
        for change in (
            dict(y=61),
            dict(y=63),
            dict(y=62.3),
            dict(life=19),
            dict(air=290),
            dict(food=15),
            dict(coal=1),
            dict(torch=4),
            dict(hand="air"),
            dict(wooden_pickaxe=0),
            dict(damage_recent=0.6),
            dict(ticks=100 + a.request_limit - 499),
        ):
            self.assertFalse(
                a._retry_stop(dict(self.landing, **change), self.child, "drop"), change
            )
        for tr in (
            Terrain(open_below=True),
            Terrain(open_side=True),
            Terrain(edge=True),
            Terrain(hot=True),
            Terrain(mode="water"),
            Terrain(landing=0.11),
        ):
            a.terrain = tr
            self.assertFalse(a._retry_stop(self.landing, self.child, "drop"), tr)
        a.terrain = Terrain()
        self.child.last_y = 63
        self.assertFalse(a._retry_stop(self.landing, self.child, "drop"))
        self.child.last_y = 64
        a.budget.deadline = 1684
        self.assertFalse(a._retry_stop(self.landing, self.child, "drop"))
        self.assertFalse(a.bank_used)

    def test_retry_invalidated_by_liquid_or_drift_or_lost_reserve(self):
        a = self.day
        self.assertTrue(a._retry_stop(self.landing, self.child, "drop"))
        for change, phase in (
            (dict(y=62.3), "unstable"),
            (dict(x=0.72), "drift"),
            (dict(ticks=242), "unstable"),
        ):
            s = dict(self.landing, **change)
            self.assertEqual(
                a.retry.step(s, self.rgb, Terrain(), "clear"), (phase, None)
            )
        water = np.full_like(self.rgb, (4, 45, 180))
        self.assertEqual(
            a.retry.step(self.landing, water, Terrain(), "clear"), ("unsafe", None)
        )
        cmd = a._resume_bore({"pov": self.rgb}, dict(self.landing, air=280))
        self.assertEqual(cmd, {"sneak": 1})
        self.assertIsNone(a.active)
        self.assertTrue(a.post_bore)
        self.assertIsNone(a.retry)

    def test_turn_only_then_different_dry_square_and_settle(self):
        a = self.day
        s = dict(self.entry, ticks=108, sky=0, sky_light=12)
        self.assertFalse(a._retry_stop(dict(s, sky_light=1), self.child, "canopy"))
        self.assertFalse(a._retry_stop(dict(s, cobblestone=1), self.child, "narrow"))
        self.assertFalse(a._retry_stop(dict(s, ticks=340), self.child, "wet"))
        self.assertFalse(a._retry_stop(s, self.child, "lava"))
        self.assertTrue(a._retry_stop(s, self.child, "canopy"))
        phase, cmd = a.retry.step(s, self.rgb, Terrain(), "clear")
        self.assertEqual(phase, "turn")
        self.assertNotIn("forward", cmd)
        new = dict(s, yaw=90, ticks=120)
        self.assertEqual(
            a.retry.step(new, self.rgb, Terrain(edge=True), "clear"), ("unsafe", None)
        )
        self.assertEqual(a.retry.step(new, self.rgb, Terrain(), "clear")[0], "shift")
        for tick in range(130, 138):
            row = dict(new, x=-0.38, ticks=tick)
            phase, cmd = a.retry.step(row, self.rgb, Terrain(), "clear")
            self.assertEqual(phase, "ready" if tick == 137 else "settle")
            self.assertEqual(cmd, {"sneak": 1})
        self.assertFalse(a._retry_stop(s, self.child, "narrow"))

    def test_early_water_faces_away_before_any_motion(self):
        a = self.day
        s = dict(self.entry, ticks=120)
        self.assertTrue(a._retry_stop(s, self.child, "wet"))
        self.assertAlmostEqual(abs(a.retry.heading), 180)
        for i in range(18):
            phase, cmd = a.retry.step(s, self.rgb, Terrain(), "clear")
            self.assertEqual(phase, "turn")
            self.assertNotIn("forward", cmd)
            s = dict(s, yaw=s["yaw"] + cmd["camera"][1], ticks=s["ticks"] + 1)
        self.assertEqual(
            a.retry.step(s, self.rgb, Terrain(path=True), "block"), ("unsafe", None)
        )
        self.assertEqual(a.retry.step(s, self.rgb, Terrain(), "clear")[0], "shift")

    def test_does_not_relabel_same_cell_as_new_or_retry_bank(self):
        s = state(x=0.97)
        r = BoreRetry("narrow", s, 0)
        self.assertEqual(
            r.step(dict(s, x=0.04, ticks=141), self.rgb, Terrain(), "clear"),
            ("no_new_site", None),
        )
        self.day.bank_used = True
        self.assertFalse(self.day._retry_stop(self.landing, self.child, "drop"))

    def test_surface_budget_across_detours_does_not_cut_an_active_harvest(self):
        a = self.day
        a.reset()
        a.stage = a.active = "coal"
        a.empty_coal = a.SEARCH_TICKS - 1
        a.phase = "recall"
        a._charge_surface(self.entry)
        self.assertTrue(a._surface_exhausted(self.entry))
        for phase in ("cut", "approach", "pickup", "align", "swim", "verify", "equip"):
            a.phase = phase
            self.assertFalse(a._surface_exhausted(self.entry))
        a.phase = "scan"
        a.trace = dict(source="ore", decision=True, box=[0.5, 0.5, 0.15, 0.1])
        a._charge_surface(self.entry)
        self.assertFalse(a._surface_exhausted(dict(self.entry, ticks=112)))
        self.assertTrue(a._surface_exhausted(dict(self.entry, ticks=113)))
        a.surface_remaining = 300
        a._stop("timeout")
        self.assertFalse(a._surface_available(self.entry))
        self.assertIsNone(a.surface_remaining)

    def test_post_entry_budget_is_shared_even_between_requests(self):
        a = self.day
        a.active = None
        a.after_entry = 159
        self.assertTrue(a._surface_available(self.landing))
        a.stage = "coal"
        a.phase = "scan"
        a._charge_surface(self.landing)
        self.assertTrue(a._surface_exhausted(self.landing))
        self.assertFalse(a._surface_available(self.landing))
        a.after_entry = 0
        a.budget.band = "hazard"
        self.assertFalse(a._surface_available(self.landing))
        a.budget.band = "clear"
        a.budget.deadline = 1300
        self.assertFalse(a._surface_available(self.landing))


class DamageTests(unittest.TestCase):
    def setUp(self):
        self.a = ControlDay(None, None, None)
        self.addCleanup(self.a.close)
        self.mock = MockSurviveEnv(action_repeat=1, privileged=False)
        self.mock.reset()
        self.addCleanup(self.mock.close)
        self.view = AgentEnvView(self.mock)
        self.a._env = self.view
        self.img = frame()
        sensor = patch("mc_rl.p67_day.observe", return_value=Terrain())
        self.sensor = sensor.start()
        self.addCleanup(sensor.stop)

    def sense(self, y, hp=20, **more):
        obs = self.mock._obs()
        obs["pov"] = self.img
        obs["life_stats"].update(life=hp, **more)
        obs["location_stats"].update(ypos=y, pitch=8)
        s = self.a._observe(obs)
        self.a.mem.ticks += 1
        return s

    def fall(self):
        self.a.stage = "explore"
        self.sense(71)
        self.sense(69)
        self.sense(66.6)
        return self.sense(65, 16)

    def test_single_recent_height_loss_then_dry_full_recovery(self):
        a = self.a
        s = self.fall()
        self.assertEqual(a.rest_since, s["ticks"])
        self.assertEqual(a._rest(s)["sneak"], 1)
        for i in range(1, 81):
            s = self.sense(65, 20 if i >= 39 else 16)
            action = a._rest(s)
            if i < 80:
                self.assertNotIn("forward", action)
        self.assertIsNone(action)
        self.assertIsNone(a.retreat_reason)
        self.assertTrue(a.probe_used)
        self.assertEqual(a.probe_until, s["ticks"] + 320)
        a.trace.update(a.diag)
        self.sense(65, 19)
        self.assertEqual(a.retreat_reason, "exposed_hit")
        self.assertIsNone(a.probe_until)
        self.assertNotIn("fall_check", a.trace)

    def test_second_hit_and_wet_or_level_damage_do_not_release_retreat(self):
        a = self.a
        self.fall()
        self.sense(65, 15)
        self.assertIsNone(a.rest_since)
        self.assertEqual(a.retreat_reason, "damage")
        a.reset()
        a.stage = "explore"
        self.sense(65)
        self.sense(65, 16)
        self.assertIsNone(a.rest_since)
        a.reset()
        a.stage = "explore"
        self.sense(71)
        self.sense(65, 16, air=294)
        self.assertIsNone(a.rest_since)
        self.assertIsNotNone(a.retreat_reason)

    def test_abort_if_probe_stalls_or_recovery_would_cross_reserve(self):
        a = self.a
        s = self.fall()
        a.budget.deadline = s["ticks"] + 1799
        self.assertIsNone(a._rest(s))
        self.assertEqual(a.retreat_reason, "damage")
        a.reset()
        self.sense(65)
        a.mem.ticks = 400
        a.probe_until = 400
        a.probe_origin = (a.last_state["x"], a.last_state["z"])
        self.sense(65)
        self.assertEqual(a.retreat_reason, "probe_timeout")

    def test_water_handoff_is_bounded_and_unsafe_ground_vetoes_translation(self):
        a = self.a
        s = state()
        a.damage_tick = 92
        a.retreat_reason = "damage"
        a._leave_water(s)
        self.assertEqual(a._clear_shore(dict(s, ticks=102)), {"forward": 1})
        a.terrain = Terrain(path=True)
        self.assertIsNone(a._clear_shore(dict(s, ticks=103)))
        self.assertIsNone(a.shore_walk)
        self.assertEqual(a.retreat_reason, "damage")
        a.terrain = Terrain()
        a._leave_water(s)
        self.assertIsNone(a._clear_shore(dict(s, ticks=134)))
        self.assertIsNone(a.shore_walk)
        json.dumps(a.trace, allow_nan=False)


class PrecisionTests(unittest.TestCase):
    def nav(self, c, *, kind="oak", dist=2, delta=4, step=False, slow=False, size=0.18):
        c.trace = dict(
            level="clear", box=(0.5, 0.5, size, 0.25), elevation=2, source=kind
        )
        c.navigate(state(pitch=0), delta, dist, kind, True, slow, step, 0.4)
        return c

    def test_near_target_one_or_two_ticks_and_turn_first(self):
        for item, kind in (("wood", "oak"), ("coal", "ore")):
            c = FineCollector(item, learned_vision=False)
            self.nav(c, kind=kind, dist=1.5)
            self.assertEqual(c.until - c.t, 1)
            self.assertEqual(c.camera[1], 1)
            self.assertIn("forward", c.stride)
            c.t = 1
            self.nav(c, kind=kind, dist=2, delta=18)
            self.assertEqual(c.until - c.t, 2)
            self.assertEqual(c.trace["precision"], "brake")
            self.assertFalse(c.stride)
            self.assertGreater(c.camera[1], 0)
            c.issue("cut", ["attack"])
            self.assertEqual(c.until - c.t, 4)
            self.assertEqual(c.stride, ["attack"])
            self.assertIsNone(c.near_view)

    def test_growth_and_expiry_use_direct_bearings_only(self):
        c = FineCollector("wood", learned_vision=False)
        self.nav(c, dist=3.0, size=0.13)
        self.assertNotIn("precision", c.trace)
        c.t += 4
        self.nav(c, dist=3, size=0.19)
        self.assertEqual(c.trace["precision"], "short")
        c.t += 2
        c.trace = dict(level="clear")
        c.navigate(state(), 0, 8, "missing", False, False, False, 0)
        self.assertEqual(c.trace["precision"], "recheck")
        self.assertFalse(c.stride)
        c.t += 12
        c.trace = dict(level="clear")
        c.navigate(state(), 0, 8, "missing", False, False, False, 0)
        self.assertEqual(c.trace["precision"], "expired")
        self.assertFalse(c.stride)
        self.assertIsNone(c.near_view)

    def test_stall_alone_cannot_cause_a_jump_and_short_speed_uses_elapsed_ticks(self):
        c = FineCollector("wood", learned_vision=False)
        c.t = 28
        self.nav(c, slow=True)
        self.assertNotIn("jump", c.stride)
        c.t += 2
        self.nav(c, step=True)
        self.assertIn("jump", c.stride)
        self.assertEqual(
            c._stride_ticks(Step.here(state(ticks=31)), Step.here(state(ticks=30))), 1
        )

    def hunt(self):
        h = GuardedHunt(device="cpu", sam=False, learned_vision=False)
        self.addCleanup(h.close)
        h.previous = Step.here(state())
        h.terrain = Terrain()
        h.level = "clear"
        return h

    def test_guard_preserves_a_dry_step_and_never_overrides_swimming(self):
        h = self.hunt()
        h._issue("approach", ["forward", "jump"])
        self.assertIn("jump", h.keys)
        h.terrain = Terrain(open_side=True)
        h._issue("approach", ["forward", "jump"])
        self.assertEqual(h.keys, ["sneak"])
        self.assertEqual(h.trace["jump_veto"], "takeoff")
        h._issue("swim", ["forward", "jump"])
        self.assertIn("jump", h.keys)
        self.assertTrue(bad_landing(Terrain(), "block"))

    def test_new_ledge_stops_second_tick(self):
        h = self.hunt()
        h._issue("approach", ["forward", "jump"])
        h.t += 1
        env = SimpleNamespace(action_space=SimpleNamespace(no_op=dict), action_repeat=1)
        with patch("mc_rl.p67_precision.observe", return_value=Terrain(edge=True)):
            cmd = h(dict(pov=frame()), env)
        self.assertEqual(cmd["sneak"], 1)
        self.assertNotIn("jump", cmd)
        self.assertEqual(h.trace["jump_veto"], "stride")
        self.assertEqual(h.until, h.t)

    def test_three_same_area_zero_contact_losses_trigger_short_ban(self):
        h = self.hunt()
        h.t = 100
        h.track.box = (0.5, 0.5, 0.15, 0.15)
        h.track.heading = 15
        h.track.confirmed = 70
        h.lost_views.extend([(5, 0.5, 0.5, 20), (50, 0.5, 0.5, 4)])
        h._missing(frame())
        self.assertEqual(h.trace["released"], "lost_before_swing")
        self.assertTrue(h.failed)
        self.assertFalse(h.lost_views)
        self.assertNotIn("attack", h.keys)
