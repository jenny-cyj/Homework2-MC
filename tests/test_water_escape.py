"""Small independent regression checks for the water option, without Malmo."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from mc_rl.water_escape import Escape, sectors
from mc_rl.water_policy import Actor
from mc_rl.water_recovery import Recovery
from scripts.train_water_ppo import Batch
from scripts.water_jobs import queue


class WaterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.frame = np.empty((512, 512, 3), np.uint8)
        self.frame[:256] = [85, 130, 210]
        self.frame[256:285] = [65, 100, 31]
        self.frame[285:] = [25, 52, 203]
        self.env = SimpleNamespace(action_space=SimpleNamespace(no_op=dict))
        self.runner = Escape(None, "heuristic")

    def step(self, y, air=300, yaw=0, x=0):
        return self.runner(
            {
                "pov": self.frame,
                "life_stats": {"air": air},
                "location_stats": {"ypos": y, "yaw": yaw, "xpos": x},
            },
            self.env,
        )

    def test_horizon(self):
        m, o, w = sectors(self.frame, 360)
        self.assertEqual(o.min(), 1)
        self.assertAlmostEqual(w[0], 29 * np.cos(np.deg2rad(2.6)))
        self.frame[230:256] = [97, 97, 97]
        m, o, w = sectors(self.frame, -360)
        self.assertEqual(o.max(), 0)
        self.assertTrue(m[35] and m[1] and not m[18])

    def test_ceiling(self):
        self.assertFalse(self.step(57, 150).get("forward"))
        self.frame[:100] = [48, 48, 48]
        a = self.step(57.1, 149)
        self.assertEqual((a["jump"], a["forward"]), (1, 1))
        self.runner.reset()
        self.assertFalse(self.runner.ready)
        self.assertIsNone(self.runner.surface)

    def test_blocked_vertical(self):
        for _ in range(8):
            a = self.step(60.2, 80)
        self.assertTrue(a["jump"] and a["forward"])
        self.assertFalse(self.runner.ready)

    def test_step_out_and_reentry(self):
        self.step(63)
        self.runner.swim = 12
        self.runner.seen.fill(1)
        self.runner.goal = 0
        self.step(64.24)
        self.assertNotIn("jump", self.step(64))
        self.assertFalse(self.runner.ready)
        self.assertNotIn("forward", self.step(64, x=4))
        self.assertTrue(self.runner.ready)
        self.assertTrue(self.step(62, 240, x=4)["jump"])
        self.assertFalse(self.runner.ready)

    def test_angular_equivariance(self):
        b = Batch(16, 91, True)
        x = b.obs()
        self.assertEqual(tuple(x.shape), (16, 36, 13))
        actor = torch.jit.script(Actor(True))
        y, v = actor(x)
        z, w = actor(x.roll(9, 1))
        self.assertTrue(torch.allclose(z, y.roll(9, 1)))
        self.assertTrue(torch.allclose(w, v, atol=1e-6))
        reward, _mask, _ = b.step(y.argmax(1).numpy())
        self.assertTrue(torch.isfinite(reward).all())

    def test_expert_and_overhang_memory(self):
        with TemporaryDirectory() as folder:
            ckpt = str(Path(folder) / "water.pt")
            torch.jit.script(Actor(True)).save(ckpt)
            option = Recovery(ckpt, ckpt)
            option.bypass = 1
            option.history = [(0.5, 53, 0.5), (0.5, 59, 5.5)]
            option.clear.fill(1)
            option.choose()
            self.assertEqual(option.trace["expert"], "water")
            self.assertEqual(option.trace["features"][18][0], 0)
            self.assertEqual(option.trace["features"][0][0], 1)
            self.assertTrue((option.clear == 1).all())
            option.clear.fill(0)
            option.choose()
            self.assertEqual(option.trace["expert"], "blind")
            option.reset()
            self.assertIsNone(option.overhang)
            self.assertIsNone(option.last_heading)

    def test_plan(self):
        with TemporaryDirectory() as folder:
            for _ in range(2):
                queue(folder, "dev", "rule", [0, 1], ["deep", "roof"])
            self.assertEqual(len(list(Path(folder).glob("queue/*.json"))), 4)


if __name__ == "__main__":
    unittest.main()
