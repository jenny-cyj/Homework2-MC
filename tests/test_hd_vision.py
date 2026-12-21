import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mc_rl.features import vector_size
from mc_rl.hd_vision import build_hd
from mc_rl.imitation import load_demos, train_bc
from mc_rl.macros import NUM_MACROS
from mc_rl.models import ActorCritic, save_checkpoint, load_checkpoint


class HDTests(unittest.TestCase):
    def test_transfer_mask_gradients_and_restore(self):
        torch.manual_seed(17)
        old = ActorCritic(vector_size(), NUM_MACROS, arch="practice_cnn",
                          preserve_tasks=("tools",), learn_escape=True, torch_setup=True)
        model = build_hd(old, 512)
        obs = dict(vec=torch.zeros(2, vector_size()), mask=torch.ones(2, NUM_MACROS, dtype=torch.bool),
                   pov=torch.randint(256, (2, 512, 512, 3), dtype=torch.uint8))
        obs["mask"][:, -1] = False
        obs["vec"][:, 3] = 1
        expected = old(model._base_obs(obs))
        actual = model(obs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        opt = torch.optim.Adam(model.hd.parameters(), lr=.001)
        for _ in range(2):
            opt.zero_grad()
            scores, _ = model(obs)
            self.assertTrue((scores.softmax(1)[:, -1] == 0).all())
            (-scores.log_softmax(1)[:, 1].mean()).backward()
            opt.step()
        for p in (model.hd.fine[0][0].weight, model.hd.coarse[0][0].weight, model.hd.queries.bias):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        for k, p in old.state_dict().items():
            self.assertTrue(torch.equal(p, model.state_dict()[k]))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"model.pt"
            save_checkpoint(path, model)
            restored, _ = load_checkpoint(path, upgrade=True)
            self.assertEqual(restored.config(), model.config())
            torch.testing.assert_close(restored(obs), model(obs))

    def test_streaming_order_and_invalid_label_filter(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, seed in enumerate((40, 41)):
                path = Path(d)/f"{i}.npz"
                frames = np.arange(i*4, i*4+4, dtype=np.uint8)[:, None, None, None]
                np.savez_compressed(path, pov=np.broadcast_to(frames, (4, 64, 64, 3)),
                                    vec=np.zeros((4, vector_size()), np.float32),
                                    mask=np.ones((4, NUM_MACROS), bool), groups=np.full(4, seed),
                                    labels=np.array([1, -1, 2, 1]))
                paths.append(path)
            cached = load_demos(paths, frame_dir=d)
            eager = load_demos(paths)
            idx = np.array([5, 0, 5, 3, 7])
            np.testing.assert_array_equal(cached['pov'][idx], eager['pov'][idx])
            opts = dict(epochs=1, batch_size=2, device="cpu", seed=22, log_fn=lambda *_: None)
            _, streamed = train_bc(cached, **opts)
            _, baseline = train_bc(eager, **opts)
            self.assertEqual(streamed, baseline)
            self.assertEqual(streamed[0]['val_samples'], 3)

    def test_bad_initialization(self):
        old = ActorCritic(vector_size(), NUM_MACROS, arch="cnn")
        with self.assertRaises(ValueError):
            build_hd(old, 512)
