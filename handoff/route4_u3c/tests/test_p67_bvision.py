"""Offline review and worker checks. No game, network or training needed."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from mc_rl.mock_env import MockSurviveEnv
from mc_rl.p67_bvision import HASHES, ROOT, enable, verify
from mc_rl.p67_day import Day
from mc_rl.p67_hunt import Hunt
from mc_rl.p67_precision import GuardedHunt
from survive_day.eval import AgentEnvView, agent_pov_size


DEV = ROOT / "runs/route4/ppo"
REVIEW = ROOT / "vision_b"
if not REVIEW.is_dir():
    REVIEW = DEV / "u4dev/vision_b"
IMAGE = ROOT / "check/animal.png"
if not IMAGE.is_file():
    IMAGE = DEV / "p67/episodes/Y2LearnB/bankSheep_p7/174.png"


class Validation(unittest.TestCase):
    def test_off_does_not_touch_private_bundle(self):
        agent = object()
        self.assertIs(enable(agent, "off"), agent)
        with self.assertRaises(ValueError):
            enable(agent, "V5")

    def test_corrupt_bundle_fails_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                verify(folder)
            for name in HASHES:
                (Path(folder) / name).write_bytes(b"unexpected")
            with self.assertRaises(ValueError):
                verify(folder)


@unittest.skipUnless(REVIEW.is_dir(), "Requires the private B review bundle")
class ReviewedDay(unittest.TestCase):
    def setUp(self):
        self.env = MockSurviveEnv(action_repeat=1, privileged=False)
        self.addCleanup(self.env.close)
        self.obs = self.env.reset()
        self.obs["pov"] = np.zeros((512, 512, 3), dtype=np.uint8)
        self.logs = tempfile.TemporaryDirectory()
        self.addCleanup(self.logs.cleanup)

    def build(self, version, cls=GuardedHunt):
        day = Day(None, None, lambda: cls(device="cpu", isolated=True, sam=False))
        agent = enable(day, version, REVIEW, log_dir=self.logs.name)
        self.addCleanup(agent.close)
        return agent

    def test_v4_base_hunter_and_control_hunter(self):
        for cls in (GuardedHunt, Hunt):
            agent = self.build("V4", cls)
            action = agent(self.obs, AgentEnvView(self.env))
            self.assertEqual(agent_pov_size(agent), (512, 512))
            self.assertEqual(set(action), set(self.env.action_space.no_op()))
            self.assertEqual(agent.trace["bvision"], {"version": "V4"})
            hunter = agent._child("hunt")
            self.assertTrue(hunter._crop_review)
            self.assertEqual(os.environ["ROUTE4_CHESTNUT"], "0")
            agent.close()
            self.assertTrue(hunter.remote._closed)

    def test_v51_resets_without_breaking_hunt_factory(self):
        from mc_rl import p67_hunt
        from mc_rl.day_vision import DayVision

        old_remote, old_detector = p67_hunt.Remote, DayVision.candidates
        with patch.dict(os.environ, ROUTE4_CHESTNUT="0", ROUTE4_DAMAGE_GUARD="0"):
            agent = self.build("V5.1")
            view = AgentEnvView(self.env)
            agent(self.obs, view)
            first_log = agent.vision_log
            self.assertTrue(first_log.is_file())
            hunter = agent._child("hunt")
            self.assertTrue(hunter._crop_review)
            self.assertNotEqual(old_remote, type(hunter.remote))
            self.assertEqual(os.environ["ROUTE4_DAMAGE_GUARD"], "1")
            self.assertEqual(os.environ["ROUTE4_CHESTNUT"], "1")
            self.assertTrue(DayVision.candidates.unified_review)
            agent(self.obs, view)
            self.assertEqual(first_log, agent.vision_log)
            self.assertEqual(agent.mem.ticks, 2)
            agent(self.obs, AgentEnvView(self.env))
            self.assertTrue(hunter.remote._closed)
            self.assertTrue(agent._child("hunt")._crop_review)
            self.assertEqual(agent.mem.ticks, 1)
            self.assertNotEqual(agent.vision_log, first_log)
            self.assertEqual(agent.trace["bvision"]["raw"], 0)
            agent.close()
            self.assertEqual(os.environ["ROUTE4_DAMAGE_GUARD"], "0")
            self.assertEqual(os.environ["ROUTE4_CHESTNUT"], "0")
            self.assertIs(DayVision.candidates, old_detector)
            self.assertIs(p67_hunt.Remote, old_remote)

    def test_nested_agents_refused(self):
        a, b = self.build("V5.1"), self.build("V4")
        a._child("hunt")
        with self.assertRaises(RuntimeError):
            b._child("hunt")
        a.close()
        self.assertTrue(b._child("hunt")._crop_review)

    @unittest.skipUnless(IMAGE.is_file(), "Requires a confirmed animal frame")
    def test_v51_actual_cpu_remote_and_placed_table(self):
        agent = self.build("V5.1")
        view = AgentEnvView(self.env)
        agent(self.obs, view)
        hunter = agent._child("hunt")
        hunter.local_table(dict(table_near=True, table_offset=(1, .5, 0),
                                pitch=0, yaw=0, crafting_table=0))
        self.assertTrue(hunter.workbench)
        image = cv2.imread(str(IMAGE))[:, :, ::-1].copy()
        boxes = hunter.scout_candidates(image)
        self.assertTrue(boxes)
        records = [json.loads(s) for s in agent.vision_log.read_text().splitlines()]
        self.assertTrue(records)
        self.assertTrue(all(q["pid"] != os.getpid() for q in records))
        self.assertTrue(all(q["scored"] == q["raw"] for q in records))
        agent(self.obs, view)
        audit = agent.trace["bvision"]
        self.assertEqual(audit["calls"], len(records))
        self.assertEqual(audit["scored"], sum(q["raw"] for q in records))
        agent(self.obs, view)
        self.assertEqual(agent.trace["bvision"]["calls"], 0)


if __name__ == "__main__":
    unittest.main()
