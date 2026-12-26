"""Water escape PPO on randomized geometric pools, with noisy visual proxies."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from mc_rl.water_policy import ANGLES, EXTRA, FEATURES, RAYS, Actor, encode


class Batch:
    def __init__(self, n, seed, edges=False, rect=False):
        self.rect = rect
        self.edges = edges
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.extent = np.empty((n, 4))
        self.gap = np.zeros(n)
        self.width = np.zeros(n)
        self.kind = np.zeros(n)
        self.pos = np.zeros((n, 2))
        self.prev = np.zeros(n)
        self.age = np.zeros(n)
        self.fail = np.zeros((n, len(ANGLES)))
        self.hits = np.zeros(n)
        self.reset(np.ones(n, bool))

    def reset(self, m):
        n = int(m.sum())
        if not n:
            return
        r = self.rng
        self.extent[m] = r.uniform([4, 4, 4, 3], [16, 16, 16, 15], (n, 4))
        self.gap[m] = r.uniform(-2.5, 2.5, n)
        self.width[m] = r.uniform(1.6, 4, n)
        self.kind[m] = r.choice(
            4, n, p=[0.29, 0.12, 0.21, 0.38] if self.edges else [0.45, 0.18, 0.24, 0.13]
        )
        if self.edges:
            self.extent[m, 3] = np.where(
                self.kind[m] == 3, r.uniform(7, 12, n), self.extent[m, 3]
            )
            self.gap[m] = np.where(self.kind[m] == 3, r.uniform(-4, 4, n), self.gap[m])
        if self.rect:
            mask = self.kind[m] == 3
            self.extent[m, 0] = np.maximum(7, self.extent[m, 0])
            self.extent[m, 2] = np.maximum(7, self.extent[m, 2])
            self.gap[m] = np.where(
                mask, r.choice([-1.0, 1.0], n) * r.uniform(1.7, 4.5, n), self.gap[m]
            )
        self.prev[m] = -999
        self.age[m] = self.hits[m] = 0
        self.pos[m] = self.fail[m] = 0

    def sense(self):
        x, z = self.pos.T
        a, b, c, d = self.extent.T
        dx, dz = RAYS.T

        def div(pos, neg, v):
            return np.where(v > 0, pos[:, None], -neg[:, None]) / np.where(
                abs(v) > 1.0e-6, v, 1.0e-8
            )

        tx = div(c - x, a + x, dx)
        tz = div(d - z, b + z, dz)
        tx[:, abs(dx) < 1e-6] = 1e6
        tz[:, abs(dz) < 1e-6] = 1e6
        t = np.minimum(tx, tz)
        front = (dz > 0) & (tz < tx)
        g = abs(x[:, None] + t * dx - self.gap[:, None])
        k = self.kind[:, None]
        free = (
            (k == 0)
            | ((k == 1) & ~front)
            | ((k >= 2) & front & (g < self.width[:, None]))
        )
        # A partly submerged rock can occlude the exit.
        u = self.gap * 0.5 - x
        v = d * 0.50 - z
        proj = u[:, None] * dx + v[:, None] * dz
        disc = (2.18 if self.edges else 1.45) ** 2 - (
            u[:, None] * dz - v[:, None] * dx
        ) ** 2
        rock = np.where(
            (disc >= 0) & (proj > 0) & (k == 3),
            proj - np.sqrt(np.maximum(disc, 0)),
            1e6,
        )
        if self.rect:
            # Intersect the viewing rays with a rock having vertical sides.
            def slab(center, half, ray):
                v = np.where(abs(ray) > 1e-7, ray, 1e-8)
                e = (center - half)[:, None] / v
                h = (center + half)[:, None] / v
                return np.minimum(e, h), np.maximum(e, h)

            l, r = slab(u, np.abs(self.gap) * 0.5 + 1.5, dx)
            front, back = slab(d - 4 - z, 1, dz)
            enter = np.maximum(l, front)
            leave = np.minimum(r, back)
            rock = np.where((enter > 0) & (leave >= enter) & (k == 3), enter, 1e6)
        free &= rock > t
        return np.maximum(0.01, np.minimum(rock, t)), free

    def obs(self):
        r = self.rng
        t, f = self.sense()
        self.sensed = (t, f)
        noise = r.normal(0, 0.07, t.shape)
        op = np.where(r.random(t.shape) < (0.003 if self.edges else 0.018), ~f, f)
        clear = np.clip(op * 0.94 + 0.03 + noise, 0, 1)
        wall = np.clip((1.0 - op) * 0.96 + 0.01 + r.normal(0, 0.07, t.shape), 0, 1)
        near = np.clip(4.0 / (1 + t) + r.normal(0, 0.034, t.shape), 0, 1)
        if self.rect:
            near = np.clip(
                4.0 / (1 + t) * r.uniform(0.83, 1.12, (self.n, 1))
                + r.normal(0, 0.022, t.shape),
                0,
                1,
            )
            clear = op.astype(float)
            wall = 1 - clear
        return encode(clear, near, wall, self.prev, self.fail, self.edges)

    def potential(self):
        x, z = self.pos.T
        a, b, c, d = self.extent.T
        clos = np.minimum(np.minimum(a + x, c - x), b + z)
        slot = np.hypot(np.maximum(0, abs(self.gap - x) - self.width * 0.7), d - z)
        if self.rect:
            # Reward steady progress to a useful corner, then the gap.
            edge = self.gap * 0.5
            margin = np.abs(self.gap) * 0.5 + 2.1

            def path(corner):
                return (
                    np.hypot(corner - x, d - 5.6 - z)
                    + 2.9
                    + np.hypot(corner - self.gap, 2.7)
                )

            around = np.minimum(path(edge - margin), path(edge + margin))
            slot = np.where((self.kind == 3) & (z < d - 5.6), around, slot)
        return np.where(
            self.kind >= 2,
            slot,
            np.where(self.kind == 1, clos, np.minimum(clos, d - z)),
        )

    def step(self, a):
        idx = np.arange(self.n)
        t, f = (arr[idx, a] for arr in self.sensed)
        old = self.potential()
        length = self.rng.uniform(0.92, 1.55, self.n)
        ok = f & (t <= length)
        bump = (~f) & (t < length + 0.32)
        move = np.where(
            f, np.minimum(length, t), np.minimum(length, np.maximum(t - 0.32, 0))
        )
        self.pos += RAYS[a] * move[:, None]
        steer = np.where(
            self.prev < -500, 0, 1 - np.cos(np.deg2rad(ANGLES[a] - self.prev))
        )
        self.prev[:] = ANGLES[a]
        self.age += 1
        self.fail *= 0.83
        self.fail[bump] = np.maximum(
            self.fail[bump], np.exp(3 * (RAYS[a[bump]] @ RAYS.T - 1))
        )
        self.hits += bump
        done = ok | (self.age >= 28)
        reward = (
            0.28 * (old - self.potential())
            - 0.12
            - (0.28 if self.rect else 0.19) * steer
            - 0.95 * bump
            + 3.0 * ok
            - 1.5 * (done & ~ok)
        )
        stats = np.array(
            [
                done.sum(),
                ok.sum(),
                (ok & (self.hits == 0)).sum(),
                bump.sum(),
                self.age[done].sum(),
            ]
        )
        self.reset(done)
        return torch.Tensor(reward), torch.Tensor((~done).astype("f")), stats


def train(folder, updates, seed, init=None, edges=False, rect=False):
    folder.mkdir(parents=True, exist_ok=False)
    config = {
        "seed": seed,
        "updates": updates,
        "edges": edges,
        "rect": rect,
        "init": str(init) if init else None,
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = Actor(edges)
    if init:
        model.load_state_dict(
            torch.load(init, map_location="cpu", weights_only=True)["model"]
        )
    opt = torch.optim.Adam(model.parameters(), lr=0.00038 if init else 0.001, eps=1e-5)
    n, h = 64, 16
    env = Batch(n, seed, edges, rect)
    started = time.monotonic()
    best = -1
    for u in range(1, updates + 1):
        data = []
        with torch.no_grad():
            for _ in range(h):
                x = env.obs()
                logits, v = model(x)
                p = Categorical(logits=logits)
                a = p.sample()
                r, alive, _ = env.step(a.numpy())
                data.append((x, a, p.log_prob(a), v, r, alive))
            x, a, lp, v, r, alive = map(torch.stack, zip(*data))
            boot = model(env.obs())[1]
            adv = torch.zeros_like(r)
            acc = 0.0
            for k in reversed(range(h)):
                acc = r[k] + 0.987 * alive[k] * (boot + 0.95 * acc) - v[k]
                adv[k] = acc
                boot = v[k]
            ret = (v + adv).flatten()
            adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten()
            x, a, lp = x.flatten(0, 1), a.flatten(), lp.flatten()
        for _ in range(4):
            for j in torch.randperm(n * h).split(256):
                logits, value = model(x[j])
                p = Categorical(logits=logits)
                ratio = (p.log_prob(a[j]) - lp[j]).exp()
                pg = -torch.minimum(
                    adv[j] * ratio, adv[j] * ratio.clamp(0.8, 1.2)
                ).mean()
                loss = (
                    pg
                    + 0.35 * (value - ret[j]).square().mean()
                    - 0.016 * p.entropy().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 0.6, error_if_nonfinite=True
                )
                opt.step()
        if u % 10 == 0 or u == 1 or u == updates:
            with torch.no_grad():
                val = Batch(256, 441, edges, rect)
                stats = np.zeros(5)
                for _ in range(48):
                    act = model(val.obs())[0].argmax(1)
                    stats += val.step(act.numpy())[2]
            episodes, ok, clear, hits, ticks = stats
            score = (ok + 0.35 * clear - 0.006 * ticks - 0.025 * hits) / episodes
            row = {
                "update": u,
                "steps": u * n * h,
                "episodes": int(episodes),
                "success": ok / episodes,
                "clean": clear / episodes,
                "hits": int(hits),
                "mean": ticks / episodes,
                "reward": r.mean().item(),
                "seconds": round(time.monotonic() - started, 1),
            }
            print(json.dumps(row), flush=True)
            with (folder / "train.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            torch.save(
                {
                    "update": u,
                    "seed": seed,
                    "features": FEATURES + (EXTRA if edges else ()),
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                },
                folder / f"{u}.pt",
            )
            if score > best:
                best = score
                torch.jit.script(model).save(str(folder / "best.pt"))
                (folder / "best.json").write_text(json.dumps(row))
            if u % 40 == 0 or u == updates:
                torch.jit.script(model).save(str(folder / f"actor{u}.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--seed", type=int, default=804)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--rect", action="store_true")
    train(**vars(parser.parse_args()))
