"""采集被游戏错误中断时，已有示范应仍可读取。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mc_rl.imitation import collect


class InterruptedVec:
    num_envs = 1

    def __init__(self):
        self.calls = 0
        self.obs = {"vec": np.zeros(67, dtype=np.float32),
                    "pov": np.zeros((64, 64, 3), dtype=np.uint8),
                    "mask": np.ones(33, dtype=bool)}

    def reset(self, tasks, seeds, records):
        return [self.obs], [0]

    def step_one(self, *args):
        pass

    def poll(self, waiting):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("game disconnected")
        return [(0, (self.obs, 0.0, False, {}, 0))]


class CollectionTest(unittest.TestCase):
    def test_game_error_preserves_collected_demonstrations(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.npz"
            with self.assertRaisesRegex(RuntimeError, "game disconnected"):
                collect(InterruptedVec(), None, 10, ["wood"], [1000],
                        out_path=path, log_fn=lambda _: None)
            with np.load(path) as data:
                self.assertEqual(len(data["labels"]), 2)
                self.assertTrue(data["mask"][np.arange(2), data["labels"]].all())

    def test_failed_save_does_not_destroy_previous_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.npz"
            np.savez_compressed(path, labels=np.array([12]))
            with patch("mc_rl.imitation.np.savez_compressed", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    collect(InterruptedVec(), None, 10, ["wood"], [1000],
                            out_path=path, log_fn=lambda _: None)
            with np.load(path) as data:
                np.testing.assert_array_equal(data["labels"], [12])

    def test_empty_collection_is_rejected_before_reset(self):
        with self.assertRaises(ValueError):
            collect(InterruptedVec(), None, 0, ["wood"], [1000])
