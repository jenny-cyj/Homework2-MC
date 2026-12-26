"""Option for confirmed water starts. Uses only public RGB, pose deltas and air."""

import math

import numpy as np
import torch

from mc_rl.features import snapshot
from mc_rl.water_policy import ANGLES, encode


def wrap(a):
    return (a + 180) % 360 - 180


def sectors(frame, yaw):
    # Sample three rays per action, use a horizontal camera. Water starts below
    # the horizon. Colour on the horizon separates cliffs from unobstructed sky.
    rel = wrap(ANGLES - yaw)
    mask = np.abs(rel) < 54
    theta = np.deg2rad(rel[mask, None] + np.array([-2.6, 0, 2.6]))
    u = (256 + 119.4 * np.tan(theta)).astype(int)
    rgb = frame[246:436, u, :].astype(np.float32)
    r, g, b = rgb.transpose(3, 0, 1, 2)
    open_sky = ((b[:8] > r[:8] * 1.14) & (b[:8] > g[:8] * 1.06)).mean(0)
    wet = (b[10:] > g[10:] * 1.32) & (b[10:] > r[10:] * 1.32) & (b[10:] > 55)
    line = np.argmax(np.concatenate((wet[:-1] & wet[1:], np.ones_like(wet[:1]))), 0)
    # Correct for the wider projection of rays near the image edges.
    span = np.median(line * np.cos(theta), 1)
    return mask, open_sky.mean(1), span


class Escape:
    pov_size = (512, 512)

    def __init__(self, model, arm="ppo"):
        if arm not in ("ppo", "v2", "pilot", "heuristic"):
            raise ValueError(arm)
        if arm == "heuristic" and model:
            raise ValueError("Heuristic requires no weights")
        self.arm = arm
        self.refine = arm != "v2"
        self.actor = (
            torch.jit.load(str(model), map_location="cpu").eval() if model else None
        )
        if arm != "heuristic" and self.actor is None:
            raise ValueError("Missing swim policy")
        self.reset()

    def reset(self):
        self.t = 0
        self.clear = np.zeros(len(ANGLES))
        self.span = self.clear.copy()
        self.seen = np.full(len(ANGLES), -1000)
        self.failed = self.clear.copy()
        self.goal = None
        self.land = None
        self.history = []
        self.swim = 0
        self.breath = 0
        self.ready = False
        self.trace = {}
        self.last_pick = -1
        self.bypass = 0
        self.surface = None
        self.last_dry = 0

    def choose(self):
        near = self.span
        if self.refine and self.clear.min() > 0.95:
            # Open waterline can be only a few pixels below the horizon.
            near = (np.roll(near, -1) + 2 * near + np.roll(near, 1)) / 4
        prev = self.goal if self.goal is not None else -999
        x = encode(
            self.clear[None],
            near[None],
            1 - self.clear[None],
            np.array([prev]),
            self.failed[None],
            edges=True,
        )
        if self.actor is None:
            z = x[0].numpy()
            score = 4 * z[:, 0] + z[:, 1] + 0.42 * z[:, 3] - 3 * z[:, 4] + 0.3 * z[:, 5]
            prob = None
        else:
            with torch.no_grad():
                logits, _ = self.actor(x)
                score = logits[0].numpy()
                prob = float(logits[0].softmax(0).max())
        a = int(score.argmax())
        self.trace["features"] = x[0].tolist()
        self.goal = float(ANGLES[a])
        self.last_pick = self.t
        self.trace.update(
            blind=bool(self.clear.max() < 0.5),
            pick=True,
            p=prob,
            shore=round(float(self.clear[a]), 2),
            near=round(float(near[a]), 2),
        )
        self.failed *= 0.82

    def __call__(self, obs, env):
        if obs["pov"].shape != (512, 512, 3):
            raise ValueError("Expected 512x512 RGB")
        s = snapshot(obs)
        x, y, z, yaw = s["x"], s["y"], s["z"], s["yaw"]
        self.history.append((x, y, z))
        self.t += 1
        self.trace = {}
        cmd = env.action_space.no_op()
        turn = 0.0
        self.breath = self.breath + 1 if s["air"] >= 299 else 0
        if self.surface is None and self.breath:
            # A just-submerged eye breaks through about 1.55 blocks above feet.
            self.surface = round(y + 1.55) if self.t > 1 else math.floor(y) + 1
        if (
            self.land is None
            and self.surface is not None
            and self.breath
            and y >= self.surface - 0.002
            and abs(y - round(y)) < 0.002
            and self.swim > 4
            and y <= self.history[-2][1] + 0.002
        ):
            self.land = (x, z)
            self.last_dry = self.t
        if self.land is not None and (not self.breath or y < self.surface - 0.08):
            self.land = None
            self.ready = False
            self.goal = None
            self.seen.fill(-1000)
            self.swim = 0
        if self.land is not None:
            self.ready = math.dist(self.land, (x, z)) >= 3.7
            phase = "safe" if self.ready else "inland"
            if not self.ready:
                cmd["forward"] = 1
                if (
                    self.t - self.last_dry > 8
                    and math.dist((x, z), self.history[-9][::2]) < 0.55
                ):
                    turn = 16.0
        elif not self.breath:
            phase = "rise"
            cmd["jump"] = 1
            if self.refine and self.t <= 4 and abs(s["pitch"]) < 10:
                # A grey stone overhang with a blue strip visible off-axis.
                rgb = obs["pov"][:215:3, ::4].astype(np.float32)
                grey = (np.ptp(rgb[:32, 40:88], axis=2) < 6).mean()
                blue = (rgb[:, :, 2] > 1.45 * rgb[:, :, 0]) & (rgb[:, :, 2] > 28)
                if grey > 0.72 and blue.mean() > 0.018:
                    self.bypass = 1
            if len(self.history) > 6 and y - self.history[-7][1] < 0.11:
                self.bypass += 1
            if self.bypass:
                phase = "bypass"
                cmd["forward"] = 1
                if self.bypass > 15 and math.dist((x, z), self.history[-15][::2]) < 0.4:
                    turn = 16.0
        else:
            cmd["jump"] = 1
            if abs(s["pitch"]) < 0.4 and self.breath >= 4:
                mask, op, span = sectors(obs["pov"], yaw)
                self.clear[mask] = op
                # Approximate range from the depressed angle of the waterline.
                dist = 119.4 * max(0.18, y + 1.73 - self.surface) / (span + 0.25)
                self.span[mask] = np.minimum(1, 4 / (1 + dist))
                self.seen[mask] = self.t
            window = (
                29 if self.refine and self.clear[round(yaw / 10) % 36] > 0.6 else 18
            )
            stalled = (
                self.swim >= window
                and math.dist((x, z), self.history[-window][::2]) < 0.58
            )
            blind = (
                self.goal is not None
                and self.clear.max() < 0.5
                and self.swim >= (44 if self.arm == "pilot" else 29)
            )
            if stalled or blind:
                if stalled:
                    self.failed = np.maximum(
                        self.failed, np.exp(3 * (np.cos(np.deg2rad(ANGLES - yaw)) - 1))
                    )
                self.goal = None
                self.seen.fill(-1000)
                self.swim = 0
            if self.goal is None and self.seen.min() < 0:
                phase = "scan"
                if self.breath >= 4:
                    turn = 20.0
            else:
                if self.goal is None or self.t - self.last_pick >= 12:
                    self.choose()
                diff = wrap(self.goal - yaw)
                turn = np.clip(diff, -16, 16)
                phase = "swim"
                if abs(diff) < 40:
                    self.swim += 1
                    cmd["forward"] = 1
                    cmd["sprint"] = 1
                else:
                    phase = "align"
        cmd["camera"] = np.array([np.clip(-s["pitch"], -12, 12), turn], np.float32)
        self.trace.update(phase=phase, goal=self.goal, ready=self.ready)
        return cmd
