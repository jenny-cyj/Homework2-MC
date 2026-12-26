"""Fixed-object approach policy. All lengths are relative, in block units."""

import numpy as np
import torch
from torch import nn

# Positive lateral displacement points to screen right.
DIRECTIONS = np.array(
    [[0, 1], [-0.7071, 0.7071], [0.7071, 0.7071], [-1, 0], [1, 0]], np.float32
)
KEYS = ("forward", "forward left", "forward right", "left", "right")
FEATURES = (
    "dx",
    "dz",
    "bearing",
    "side_speed",
    "speed",
    "last_side",
    "last_fwd",
    "step",
    "step_near",
    "air",
    "slow",
) + tuple(
    f"{k}_{j}"
    for j in range(2)
    for k in ("left", "right", "front", "end", "in_path", "near")
)
MIRROR = [0, 2, 1, 4, 3, 5, 7, 6, 9, 8]


def features(goal, vel, prev, step, air, slow, rects):
    """Batched relative goal, movement history, rise and obstacle intervals [l,r,front,end]."""
    x, z = goal.T
    v, w = vel.T
    a, b = prev.T
    cols = [
        x / 2,
        z / 8,
        x / np.maximum(0.7, z * 0.45),
        v,
        w,
        a,
        b,
        step / 4,
        np.clip((2.4 - step) / 1.6, 0, 1),
        air / 3,
        slow,
    ]
    for j in range(2):
        l, r, f, e = rects[:, j, :].T
        cols.extend(
            (
                l / 2,
                r / 2,
                f / 4,
                e / 4,
                np.clip(np.minimum(0.4 - l, r + 0.4) * 3, 0, 1),
                np.clip((3 - f) / 2, 0, 1),
            )
        )
    return np.clip(np.stack(cols, axis=1), -1, 1).astype(np.float32)


class Actor(nn.Module):
    """Left/right symmetry is enforced for observations and action scores."""

    def __init__(self):
        super().__init__()
        n = len(FEATURES)
        self.body = nn.Sequential(
            nn.Linear(n, 96), nn.Tanh(), nn.Linear(96, 64), nn.Tanh()
        )
        self.scores = nn.Linear(64, 10)
        self.value = nn.Linear(64, 1)
        order = list(range(n))
        signs = torch.ones(n)
        for i in (0, 2, 3, 5, 11, 12, 17, 18):
            signs[i] = -1.0
        for i in (11, 17):
            order[i], order[i + 1] = i + 1, i
        self.register_buffer("ix", torch.tensor(order))
        self.register_buffer("signs", signs)
        self.register_buffer("mirror", torch.tensor(MIRROR))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01 if m is self.scores else 1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.body(torch.cat((x, x[:, self.ix] * self.signs)))
        a, b = self.scores(h).chunk(2)
        logits = (a + b[:, self.mirror]) * 0.5
        # A jump pulse during flight cannot start a second jump.
        logits[:, 5:] = logits[:, 5:].masked_fill(x[:, 9:10] > 0.01, -1e8)
        u, v = h.chunk(2)
        return logits, self.value((u + v) * 0.5).flatten()
