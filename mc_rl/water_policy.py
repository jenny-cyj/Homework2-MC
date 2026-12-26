"""Water bearing actor. Adjacent directions share all weights."""

import numpy as np
import torch
from torch import nn

ANGLES = np.arange(0, 360, 10)
RAYS = np.stack((-np.sin(np.deg2rad(ANGLES)), np.cos(np.deg2rad(ANGLES))), 1)
FEATURES = (
    "open",
    "near",
    "wall",
    "previous",
    "failed",
    "margin",
    "mean_open",
    "mean_near",
    "mean_wall",
)

EXTRA = ("edge", "recess", "no_exit", "flank")


def encode(clear, near, wall, heading, failed, edges=False):
    a = np.cos(np.deg2rad(ANGLES - heading[:, None]))
    a = np.where(heading[:, None] < -500, 0.0, np.exp(6 * (a - 1)))
    margin = np.minimum(np.roll(clear, 1, 1), np.roll(clear, -1, 1))

    def mean(x):
        return (
            np.roll(x, 2, 1) + np.roll(x, 1, 1) + np.roll(x, -1, 1) + np.roll(x, -2, 1)
        ) * 0.25

    cols = [clear, near, wall, a, failed, margin, mean(clear), mean(near), mean(wall)]
    if edges:
        side = np.stack([np.roll(near, i, 1) for i in (-3, -2, -1, 1, 2, 3)])
        obstacle = np.clip((side.max(0) - near) * 3, 0, 1)
        recess = np.clip((near - side.min(0)) * 3, 0, 1)
        blind = np.broadcast_to(1 - clear.max(1, keepdims=True), near.shape)
        flank = np.maximum(np.roll(obstacle, 2, 1), np.roll(obstacle, -2, 1))
        cols.extend([obstacle, recess, blind, flank])
    return torch.from_numpy(np.stack(cols, 2).astype(np.float32))


class Actor(nn.Module):
    def __init__(self, edges=False):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Linear(len(FEATURES) + len(EXTRA) * int(edges), 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
        )
        self.head = nn.Linear(16, 1)
        self.value = nn.Sequential(nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.orthogonal_(self.head.weight, 0.05)

    def forward(self, x):
        h = self.feat(x)
        return self.head(h).squeeze(-1), self.value(
            torch.cat([h.mean(1), h.amax(1)], 1)
        ).squeeze(-1)
