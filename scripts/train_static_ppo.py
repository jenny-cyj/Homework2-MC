"""On-policy training in a vectorized local kinematic proxy for static approach."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from mc_rl.static_policy import DIRECTIONS, FEATURES, Actor, features


class Batch:
    def __init__(self, n, seed, pools=False, intro=False):
        self.intro = intro
        self.pools = pools
        self.rng = np.random.default_rng(seed)
        self.n = n
        self.goal = np.empty((n, 2))
        self.rects = np.empty((n, 2, 4))
        self.steps = np.empty((n, 2))
        self.last = np.zeros((n, 2))
        self.vel = self.last.copy()
        self.air = np.zeros(n)
        self.age = np.zeros(n)
        self.slow = np.zeros(n)
        self.bumps = np.zeros(n)
        self.reset(np.ones(n, bool))

    def reset(self, mask):
        n = int(mask.sum())
        if not n:
            return
        r = self.rng

        def u(a, b):
            return r.uniform(a, b, n)

        z = u(7, 14)
        x = u(-2.2, 2.2)
        self.goal[mask] = np.stack((x, z), 1)
        kind = r.choice(6, n, p=[0.10, 0.16, 0.24, 0.18, 0.16, 0.16])
        b = np.minimum(z - 4, u(2.5, 5.2))
        side = r.choice([-1, 1], n)
        c = side * u(0.1, 0.95)
        mid = u(0.45, 1.15)
        w = np.stack((c - mid, c + mid, b, b + 1), 1)
        w[kind < 2] = [8, 9, 12, 13]
        other = -side * u(2.7, 3.35)
        w2 = np.stack((other - 0.5, other + 0.5, b, b + u(1, 2)), 1)
        sl = kind == 4
        c2 = -side * u(0.85, 1.95)
        f2 = np.maximum(z - u(2.6, 4), b + 2.7)
        w2[sl] = np.stack((c2 - 0.9, c2 + 0.9, f2, f2 + 1), 1)[sl]
        w2[(kind != 3) & ~sl] = [8, 9, 12, 13]
        self.rects[mask] = np.stack((w, w2), 1)
        stairs = np.full((n, 2), 99.0)
        stairs[:, 0] = np.where(
            kind == 1, u(2.3, 4.4), np.where(kind == 5, z - u(2.5, 3.5), 99)
        )
        stairs[:, 1] = np.where((kind == 1) & (z >= 9), stairs[:, 0] + u(3.6, 4.5), 99)
        if self.pools:
            # Inflate non-traversable liquid patches, including lateral near misses.
            wet = r.random(n) < 0.32
            width = u(1.1, 1.95)
            offset = side * u(0.5, 2.8)
            front = np.minimum(u(2.6, 5.2), z - 4.9)
            end = np.minimum(front + u(2.2, 4.25), z - 1.8)
            w[wet] = np.stack((offset - width, offset + width, front, end), 1)[wet]
            w2[wet] = [8, 9, 12, 13]
            self.rects[mask] = np.stack((w, w2), 1)
            stairs[wet] = 99.0
        self.steps[mask] = stairs
        self.last[mask] = self.vel[mask] = 0
        self.age[mask] = self.air[mask] = self.slow[mask] = self.bumps[mask] = 0

    def obs(self):
        return torch.from_numpy(
            features(
                self.goal,
                self.vel,
                self.last,
                self.steps.min(1),
                self.air,
                self.slow,
                self.rects,
            )
        )

    def step(self, a):
        jump = a >= 5
        self.air[jump] = 3
        key = DIRECTIONS[a % 5]
        step = self.steps.min(1)
        old = np.hypot(*self.goal.T)
        # Integrate four game ticks. Lateral changes and stopping retain momentum.
        hit = np.zeros(self.n, bool)
        total = np.zeros_like(self.vel)
        for k in range(4):
            if self.intro:
                drag = np.where(self.air > 0, 0.86, 0.55)[:, None]
            else:
                drag = np.where(self.air > 0, 0.91, 0.546)[:, None]
            self.vel = drag * self.vel + (1 - drag) * key * (
                0.86 if self.intro else 0.862
            )
            if k == 0:
                if self.intro:
                    self.vel[jump] = 0.48 * self.vel[jump] + 0.52 * key[jump] * 0.84
                else:
                    self.vel[jump] = 0.45 * self.vel[jump] + 0.55 * key[jump] * 0.38
            dx, dz = (self.vel * 0.25).T.copy()
            for l, r, f, e in self.rects.transpose(1, 2, 0):
                front = (l < 0.30) & (r > -0.30) & (f >= 0.299) & (dz > f - 0.3)
                hit |= front
                dz[front] = f[front] - 0.30
                along = (e - dz > -0.299) & (f - dz < 0.299)
                dx = np.where(along & (l >= 0.299), np.minimum(dx, l - 0.3), dx)
                dx = np.where(along & (r <= -0.299), np.maximum(dx, r + 0.3), dx)
            s = self.steps.min(1)
            first, last = (2, 0) if self.intro else (3, 1)
            blocked = (dz > s - 0.3) & (
                (self.air <= last) | ((self.air == 3) & (k < first))
            )
            hit |= blocked
            dz[blocked] = s[blocked] - 0.30
            passed = (s - dz < 0.299) & ~blocked
            self.steps[passed, self.steps[passed].argmin(1)] = 99.0
            self.air[passed] = 1
            change = np.stack((dx, dz), 1)
            self.vel[abs(change - self.vel * 0.25) > 0.001] = 0
            total += change
            self.goal -= change
            self.steps -= dz[:, None]
            self.rects[:, :, :2] -= dx[:, None, None]
            self.rects[:, :, 2:] -= dz[:, None, None]
            self.rects[self.rects[:, :, 3] < -0.32] = [8, 9, 12, 13]
        self.air = np.maximum(0, self.air - 1)
        x, z = self.goal.T
        self.age += 1
        self.slow = (np.hypot(*total.T) < 0.32).astype(float)
        self.bumps += hit
        ready = (z < 1.55) & (abs(x) < 0.62) & (self.steps.min(1) > 5) & (self.air == 0)
        done = ready | (z < 0.35) | (self.age >= 25) | (abs(x) > 5)
        switch = np.abs(self.last - key).sum(1)
        rev = self.last[:, 0] * key[:, 0] < 0
        if self.intro:
            reward = (
                (old - np.hypot(x, z)) * 0.76
                - 0.29
                - 0.09 * switch
                - 0.14 * rev
                - 0.55 * hit
                - 0.47 * self.slow
            )
            reward -= jump * (0.09 + 0.48 * ((step > 2.35) | (step < 0.32)))
        else:
            reward = (
                (old - np.hypot(x, z)) * 0.76
                - 0.29
                - 0.12 * switch
                - 0.26 * rev
                - 0.75 * hit
                - 0.47 * self.slow
            )
            reward -= jump * (
                0.08
                + 0.65 * ((step > 1.60) | (step < 0.40))
                + 0.10 * np.minimum(abs(step - 1.12), 3)
            )
        reward += np.where(done, np.where(ready, 4.0 - abs(x) * 1.6, -4.0), 0.0)
        self.last = key.copy()
        stats = np.array(
            [done.sum(), ready.sum(), (ready & (self.bumps == 0)).sum(), hit.sum()]
        )
        self.arrived = ready
        self.clean = ready & (self.bumps == 0)
        self.reset(done)
        return (
            torch.tensor(reward, dtype=torch.float32),
            torch.tensor(~done, dtype=torch.float32),
            stats,
        )


def train(folder, updates, seed, init=None, pools=False, intro=False):
    folder.mkdir(parents=True, exist_ok=False)
    config = {
        "seed": seed,
        "updates": updates,
        "init": str(init) if init else None,
        "pools": pools,
        "intro": intro,
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = Actor()
    if init:
        model.load_state_dict(
            torch.load(init, map_location="cpu", weights_only=True)["model"]
        )
    opt = torch.optim.Adam(model.parameters(), lr=0.00038 if init else 0.001, eps=1e-5)
    n, h = 128, 24
    env = Batch(n, seed, pools, intro)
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
            for j in torch.randperm(n * h).split(384):
                logits, value = model(x[j])
                p = Categorical(logits=logits)
                ratio = (p.log_prob(a[j]) - lp[j]).exp()
                pg = -torch.minimum(
                    adv[j] * ratio, adv[j] * ratio.clamp(0.8, 1.2)
                ).mean()
                loss = (
                    pg
                    + 0.35 * (value - ret[j]).square().mean()
                    - 0.009 * p.entropy().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 0.6, error_if_nonfinite=True
                )
                opt.step()
        if u % 10 == 0 or u == 1 or u == updates:
            with torch.no_grad():
                val = Batch(256, 441, pools, intro)
                stats = np.zeros(4)
                for _ in range(48):
                    act = model(val.obs())[0].argmax(1)
                    stats += val.step(act.numpy())[2]
            episodes, ok, clear, hits = stats
            score = (ok + clear) / episodes - 0.001 * hits
            row = {
                "update": u,
                "steps": u * n * h,
                "episodes": int(episodes),
                "success": ok / episodes,
                "clean": clear / episodes,
                "hits": int(hits),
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
                    "features": FEATURES,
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
    parser.add_argument("--updates", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init", type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--pools", action="store_true")
    stage.add_argument(
        "--intro", action="store_true", help="First curriculum stage with easier jumps"
    )
    args = parser.parse_args()
    train(args.folder, args.updates, args.seed, args.init, args.pools, args.intro)
