"""Offline control trace tests. No policy, model or Minecraft process is required."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from scripts import p67_fixed_replay as replay


class Agent:
    pov_size = (16, 16)
    action_repeat = 1
    ate = inside = indoor_lit = False
    pending = "forward"
    stage = "wood"
    phase = "approach"
    calls = 0

    def __call__(self, obs, env):
        self.calls += 1
        return self.action


class ControlReplayTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.obs = {"pov": np.full((16, 16, 3), (11, 100, 191), np.uint8)}
        self.agent = Agent()
        self.observer = replay.Observer(self.agent, self.root, io.StringIO())
        self.observer.control = io.StringIO()
        self.state = {k: 0 for k in replay.ITEMS}
        self.state.update(
            x=2,
            y=64,
            z=1,
            yaw=15,
            pitch=1,
            life=20,
            food=18,
            air=300,
            stick=1,
            hand="air",
        )

    def tick(self, trace=None, action=None, **state):
        a = self.agent
        self.state.update(state)
        a.last_state = dict(self.state, ticks=a.calls)
        a.trace = trace if trace is not None else {}
        a.action = action if action is not None else {"forward": 1, "camera": [0, 0]}
        with redirect_stdout(io.StringIO()):
            self.assertIs(self.observer(self.obs, None), a.action)
        self.assertEqual(a.calls, len(self.observer.rows))

    def records(self):
        return [
            json.loads(line, parse_constant=self.fail)
            for line in self.observer.control.getvalue().splitlines()
        ]

    def test_default_and_opt_in_have_identical_legacy_rows(self):
        self.observer.control = None
        action = {
            "camera": np.array([0.12345678, -3.125]),
            "jump": 1,
            "forward": 1,
            "sneak": 0,
            "equip": "wooden_pickaxe",
            "craft": "none",
        }
        nav = {
            "decision": True,
            "precision": "short",
            "keys": ["attack"],
            "camera": [-100, 101],
            "fine_ticks": 1,
        }
        self.tick(nav, action)
        legacy = self.observer.stream.getvalue()
        self.assertEqual(
            json.loads(legacy),
            [
                2,
                64,
                1,
                15,
                1,
                20,
                18,
                300,
                "wood",
                "approach",
                *([0] * 8),
                "air",
                ["forward", "jump"],
                {"equip": "wooden_pickaxe"},
                [0.123, -3.125],
            ],
        )
        self.assertEqual(self.observer.frames, [[0, "0.jpg"]])
        self.assertFalse((self.root / "control_trace.jsonl").exists())
        self.agent = Agent()
        self.observer = replay.Observer(self.agent, self.root, io.StringIO())
        self.assertIsNone(self.observer.control)
        self.observer.control = io.StringIO()
        self.tick(nav, action)
        self.assertEqual(self.observer.stream.getvalue(), legacy)
        (r,) = self.records()
        self.assertEqual(r["keys"], ["forward", "jump"])
        self.assertEqual(r["camera"], action["camera"].tolist())
        self.assertEqual(r["extra"], {"equip": "wooden_pickaxe"})
        self.assertEqual(r["macro"], "forward")
        self.assertEqual(r["nav"], nav)
        self.assertEqual(r["frame"], "0.png")
        self.assertIn([r["t"], r["frame"]], self.observer.frames)
        image = cv2.imread(str(self.root / r["frame"]))
        np.testing.assert_array_equal(image[:, :, ::-1], self.obs["pov"])

    def test_coal_budget_heartbeat_and_exit(self):
        self.agent.stage = "coal"
        self.agent.phase = "scan"
        self.tick(
            {"decision": True, "search_start": 0, "empty_coal": 1, "after_entry": 0}
        )
        for t in range(1, 49):
            self.tick({"decision": t % 4 == 0, "empty_coal": t + 1, "after_entry": t})
        self.agent.stage, self.agent.phase = "bore", "equip"
        self.tick(
            {
                "decision": True,
                "previous_skill": "coal",
                "exit_reason": "no_surface_lead",
                "empty_coal": 50,
                "after_entry": 49,
            }
        )
        rows = self.records()
        self.assertEqual([r["t"] for r in rows], [0, 24, 48, 49])
        self.assertEqual(rows[0]["nav"]["search_start"], 0)
        self.assertEqual(rows[1]["nav"]["empty_coal"], 25)
        self.assertEqual(rows[2]["nav"]["after_entry"], 48)
        self.assertEqual(rows[-1]["nav"]["exit_reason"], "no_surface_lead")
        self.assertEqual(rows[-1]["stage"], "bore")
        self.assertEqual(rows[-1]["phase"], "equip")
        self.assertTrue(all(r["t"] == r["ticks"] for r in rows))

    def test_reused_macro_does_not_repeat_a_decision(self):
        trace = {
            "decision": True,
            "precision": "recheck",
            "last_direct_age": 6,
            "exit_reason": "timeout",
            "previous_skill": "coal",
        }
        self.tick(trace)
        self.tick(dict(trace, decision=False))
        self.tick(dict(trace, decision=False, risk="ledge"))
        self.tick({"decision": True, "precision": "expired"})
        rows = self.records()
        self.assertEqual([r["t"] for r in rows], [0, 2, 3])
        self.assertEqual(rows[1]["nav"], {"decision": False, "risk": "ledge"})
        self.assertEqual(rows[2]["nav"]["precision"], "expired")
        self.assertEqual(trace["previous_skill"], "coal")

    def test_veto_during_stride_and_on_takeoff(self):
        self.agent.stage = "hunt"
        self.tick({"decision": True})
        cmd = {"camera": [0.0, 0.0], "sneak": 1}
        self.tick({"jump_veto": "stride", "decision": False}, cmd)
        self.tick({"jump_veto": "stride", "decision": False}, cmd)
        self.tick({"jump_veto": "takeoff", "decision": True}, cmd)
        rows = self.records()
        self.assertEqual([r["t"] for r in rows], [0, 1, 3])
        self.assertFalse(rows[1]["nav"]["decision"])
        self.assertEqual(rows[1]["nav"]["jump_veto"], "stride")
        self.assertEqual(rows[1]["keys"], ["sneak"])
        self.assertEqual(rows[1]["frame"], "1.png")
        self.assertEqual(rows[2]["nav"]["jump_veto"], "takeoff")

    def test_retry_ready_preserves_remaining_budget(self):
        self.agent.stage = "bore"
        for i, phase in enumerate(("retry_turn", "retry_settle", "retry_ready")):
            self.agent.phase = phase
            self.tick(
                {
                    "decision": True,
                    "retry_used": True,
                    "retry_reason": "drop",
                    "retry_stable": i,
                    "remaining": 1200 - i,
                    "stone_only": i == 2,
                }
            )
        rows = self.records()
        self.assertEqual([r["nav"]["retry_stable"] for r in rows], [0, 1, 2])
        self.assertEqual(rows[-1]["nav"]["remaining"], 1198)
        self.assertTrue(rows[-1]["nav"]["stone_only"])

    def test_repeated_hits_and_landing_are_recorded(self):
        self.tick()
        self.tick({"decision": False, "fall_check": "isolated"}, life=17)
        self.tick({"decision": False, "fall_check": "interrupted"}, life=14)
        self.tick({"decision": True, "fall_check": "resume", "probe_until": 323})
        self.tick({"decision": False, "probe": "progress", "probe_until": None})
        rows = self.records()
        self.assertEqual(self.observer.events["damage"], 1)
        self.assertEqual(
            [r["nav"].get("damage") for r in rows], [None, 3, 3, None, None]
        )
        self.assertEqual(
            [r["frame"] for r in rows[1:]], [f"{t}.png" for t in range(1, 5)]
        )
        self.assertEqual(rows[-1]["nav"]["probe"], "progress")

    def test_every_nonempty_vision_call_counts_even_without_a_decision(self):
        zero = {"version": "V5.1", "calls": 0, "raw": 0, "scored": 0, "kept": 0}
        busy = dict(zero, calls=1, raw=3, scored=2, kept=1)
        for v in (zero, zero, busy, busy, zero, zero):
            self.tick({"bvision": v, "decision": False})
        rows = self.records()
        self.assertEqual([r["t"] for r in rows], [0, 2, 3])
        self.assertEqual(sum(r["nav"]["bvision"]["raw"] for r in rows), 6)
        self.assertIn([2, "2.png"], self.observer.frames)

    def test_graph_exploration_numpy_and_strict_json(self):
        self.tick({"decision": True})
        graph = {
            "plan": ("wood", "craft"),
            "ticks": np.int64(401),
            "used": np.bool_(True),
            "cost": np.inf,
            "invalid": np.float32(-np.inf),
        }
        exploration = {"leads": {"hunt": np.float32(0)}, "age": np.array([1, np.nan])}
        mask = np.ones((512, 512), np.uint8)
        self.tick(
            {
                "decision": True,
                "planner": graph,
                "exploration": exploration,
                "box": np.array([0.5, 0.5, 0.125, 0.125]),
                "mask": mask,
                "logits": mask,
                "hidden_in": mask,
            }
        )
        nav = self.records()[1]["nav"]
        self.assertEqual(
            nav["planner"],
            {
                "plan": ["wood", "craft"],
                "ticks": 401,
                "used": True,
                "cost": None,
                "invalid": None,
            },
        )
        self.assertEqual(nav["exploration"], {"leads": {"hunt": 0}, "age": [1, None]})
        self.assertEqual(nav["mask"], {"shape": [512, 512], "dtype": "uint8"})
        self.assertNotIn("logits", nav)
        self.assertNotIn("hidden_in", nav)
        self.assertTrue(np.isnan(exploration["age"][1]))
        self.assertIs(self.agent.trace["mask"], mask)

    def test_optional_png_budget_does_not_hide_injury_or_legacy_frames(self):
        with patch.object(cv2, "imwrite", return_value=True):
            for _ in range(2100):
                self.tick({"decision": True, "precision": "short"})
            self.tick({"decision": False}, life=19)
        png = [t for t, file in self.observer.frames if file.endswith(".png")]
        self.assertLessEqual(len(png), 65)
        self.assertEqual(png[-1], 2100)
        self.assertIn([6, "6.jpg"], self.observer.frames)

    def test_quiet_shelter_and_compatible_replay_index(self):
        self.agent.stage, self.agent.phase, self.agent.inside = (
            "shelter",
            "inside",
            True,
        )
        for _ in range(82):
            self.tick({"decision": True})
        self.assertEqual([r["t"] for r in self.records()], [0, 1, 81])
        replay.index(self.root, [], 10)
        html = (self.root / "index.html").read_text(encoding="utf8")
        self.assertIn("固定十图", html)
        self.assertNotIn("单客户端", html)
        (self.root / "replay.html").write_text("<!--DATA-->", encoding="utf8")
        with patch.object(replay, "__file__", str(self.root / "record10.py")):
            self.observer.publish({"seed": 1})
        result = json.loads((self.root / "index.html").read_text(encoding="utf8"))
        self.assertEqual(set(result), {"episode", "events", "rows", "frames"})
        self.assertEqual(result["rows"], self.observer.rows)
        self.assertEqual(result["frames"], self.observer.frames)
