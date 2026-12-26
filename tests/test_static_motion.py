"""CPU regression tests for static-resource PPO, perception and scoring."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mc_rl.static_motion import pool_mask, wood_at_crosshair
from mc_rl.static_policy import FEATURES, MIRROR, Actor
from mc_rl.static_vision import geometry, refresh_walls
from scripts.report_static import aggregate, metrics
from scripts.run_static_campaign import enqueue, schedule
from scripts.train_static_ppo import Batch


def opening():
    img = np.empty((512, 512, 3), np.uint8)
    img[:256] = [126, 172, 230]
    img[256:] = [84, 126, 43]
    img[180:279, 249:263] = [94, 68, 32]
    return img


POSE = {"yaw": 0, "pitch": 0, "x": 0.5, "z": 0.5}


class StaticTests(unittest.TestCase):
    def test_missing_goal(self):
        frame = opening()
        frame[:, 249:263] = frame[:, :14]
        self.assertIsNone(geometry(frame, POSE, "wood"))
        self.assertIsNone(geometry(opening(), dict(POSE, pitch=15), "wood"))

    def test_ground_and_wall(self):
        frame = opening()
        frame[244:311, 239:307] = [104] * 3
        geo = geometry(frame, POSE, "wood")
        self.assertEqual(geo["goal"], [0.0, 8.5])
        self.assertEqual(geo["walls"], [[-0.5, 1.5, 3.5, 4.5]])
        self.assertEqual(geo["pools"], [])

    def test_contiguous_patches(self):
        for k, colour in [("water", [40, 42, 163]), ("lava", [231, 113, 29])]:
            frame = opening()
            frame[332:334, 245:248] = colour
            self.assertFalse(geometry(frame, POSE, "wood")["pools"])
            for y in range(288, 313):
                scale = (y - 255.5) / 1.74
                frame[y, round(256 - 0.5 * scale) : round(256 + 2.5 * scale)] = colour
            scene = geometry(frame, POSE, "wood")
            self.assertEqual(
                scene["pools"], [{"kind": k, "rect": [-0.5, 2.5, 3.5, 6.5]}]
            )

    def test_distant_ore_contrast(self):
        frame = opening()
        frame[180:279, 249:263] = frame[180:279, :14]
        frame[231:273, 241:272] = [95] * 3
        self.assertIsNone(geometry(frame, POSE, "coal"))
        frame[233:239, 247:250] = [63] * 3
        self.assertIsNone(geometry(frame, POSE, "coal", adaptive=False))
        self.assertIsNotNone(geometry(frame, POSE, "coal"))

    def test_wood_only_retry(self):
        self.assertTrue(wood_at_crosshair(opening()))
        self.assertFalse(
            wood_at_crosshair(np.tile(np.uint8([84, 126, 43]), (512, 512, 1)))
        )

    def test_safety(self):
        pools = [{"kind": "lava", "rect": [-0.5, 2.5, 3.5, 6.5]}]
        self.assertTrue(pool_mask([], 0, 3, np.zeros(2)).all())
        safe = pool_mask(pools, 0, 2.6, np.zeros(2))
        self.assertFalse(safe[0])
        self.assertTrue(safe[3])
        self.assertFalse(safe[5:].any())
        self.assertTrue(pool_mask(pools, -1.5, 4, np.array([0, 0.86]))[0])

    def test_mirror_and_serialization(self):
        torch.manual_seed(29)
        net = Actor()
        x = Batch(32, 0, pools=True).obs()
        self.assertEqual(x.shape, (32, len(FEATURES)))
        x[:5, 9] = 1
        a, v = net(x)
        b, w = net(x[:, net.ix] * net.signs)
        torch.testing.assert_close(a[:, MIRROR], b)
        torch.testing.assert_close(v, w)
        self.assertTrue((a[:5, 5:] < -1e6).all())
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "net.pt")
            torch.jit.script(net).save(path)
            torch.testing.assert_close(torch.jit.load(path)(x)[0], a)

    def test_newly_visible_wall(self):
        frame = opening()
        frame[245:310, 240:306] = [92] * 3
        original = [[-2.0, 0.0, 2.0, 3.0]]
        updated = refresh_walls(
            frame, np.array([0.5, 3.5]), np.array([0.5, 0.5]), 7.0, original
        )
        self.assertEqual(updated, [[-2.0, 0.0, 2.0, 3.0], [-0.5, 1.5, 6.5, 7.5]])
        self.assertEqual(len(original), 1)

    def test_rollout(self):
        for intro, pools in [(True, False), (False, False), (False, True)]:
            a, b = [Batch(24, 22, intro=intro, pools=pools) for _ in range(2)]
            for i in range(27):
                actions = (np.arange(24) + i) % 5
                obs = a.obs()
                self.assertTrue(torch.isfinite(obs).all())
                torch.testing.assert_close(obs, b.obs())
                ra, alive, stats = a.step(actions)
                rb, _, _ = b.step(actions)
                torch.testing.assert_close(ra, rb)
                self.assertEqual(stats[0], (alive == 0).sum().item())

    def test_arrival_distinct_from_pickup(self):
        samples = [
            {
                "t": t,
                "keys": k,
                "camera": [0, 0],
                "nav": {},
                "equip": "none",
                "stuck": t == 2,
                "ds": 0.1,
                "x": 0,
                "z": t,
                "y": 64,
                "gap": 2 - t,
                "life": 20,
            }
            for t, k in enumerate([["forward"], [], ["forward"]])
        ]
        result = metrics(
            {
                "summary": {
                    "ticks": 3,
                    "arrive": 2,
                    "outcome": "timeout",
                    "stuck_events": 1,
                    "stuck_ticks": 1,
                },
                "rows": samples,
                "end": samples[-1],
                "spec": {"blocks": [[1, 62, 1, 2, 63, 3, "water"]]},
            }
        )
        self.assertEqual(result["pre_stuck"], 0)
        self.assertEqual(result["changes"], 1)
        self.assertEqual(result["invalid"], 1)
        self.assertEqual(result["clearance"], 1)
        self.assertEqual(result["reached"], 1)
        self.assertEqual(aggregate([result])["got"], 0)

    def test_balanced_schedule(self):
        jobs = list(schedule("model.pt"))
        self.assertEqual(len(jobs), 100)
        self.assertEqual(len(list(schedule("model.pt", candidate_only=True))), 40)
        self.assertEqual(len(list(schedule("model.pt", True))), 194)
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "models").mkdir()
            (root / "models" / "model.pt").touch()
            enqueue(root, jobs)
            self.assertEqual(len(list((root / "queue").glob("*.json"))), 100)
            with self.assertRaises(FileExistsError):
                enqueue(root, jobs)


if __name__ == "__main__":
    unittest.main()
