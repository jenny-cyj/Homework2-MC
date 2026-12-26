"""On-policy PPO in a randomized partial-observation navigation proxy, CPU."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Categorical
from mc_rl.p5_policy import Actor, CAPS, FEATURES, encode


class Batch:
    def __init__(self, n, seed, robust=False):
        self.robust = robust
        self.rng = np.random.default_rng(seed)
        self.n = n
        for field in (
            "delta",
            "dist",
            "speed",
            "age",
            "turn",
            "jump",
            "step",
            "blind",
            "slow",
            "hits",
            "lost",
        ):
            setattr(self, field, np.zeros(n))
        self.reset(np.ones(n, bool))

    def reset(self, mask):
        r = self.rng
        n = int(mask.sum())
        self.delta[mask] = r.uniform(-175, 175, n) * r.choice([1.0, 0.3], n)
        self.dist[mask] = r.uniform(2.7, 14, n)
        self.step[mask] = np.where(
            r.random(n) < 0.55, r.uniform(0.15, 0.84, n) * self.dist[mask], 99.0
        )
        for a in (
            self.speed,
            self.age,
            self.turn,
            self.jump,
            self.blind,
            self.slow,
            self.hits,
            self.lost,
        ):
            a[mask] = 0

    def obs(self):
        r = self.rng
        scan = (np.abs(self.delta) > 61) & (self.lost == 0)
        self.bearing = np.where(
            scan, 95.0, self.delta + r.normal(0, 1.2 + self.blind * 0.23, self.n)
        )
        seen = ~scan & (self.blind == 0) & (r.random(self.n) > 0.19)
        rise = (self.step < 1.6) & (r.random(self.n) > 0.28) | (
            r.random(self.n) < 0.085
        )
        if self.robust:
            self.bearing += np.where(scan, 0, r.normal(0, 3.0, self.n))
            seen &= r.random(self.n) > 0.15
            rise |= r.random(self.n) < 0.15
        self.scan = scan
        return torch.from_numpy(
            encode(
                self.bearing,
                np.where(scan, 12, self.dist * r.uniform(0.7, 1.35, self.n)),
                seen,
                scan,
                self.speed,
                self.slow,
                rise,
                self.jump,
                self.turn,
                self.blind,
            )
        )

    def step_env(self, a):
        mode = a // 3
        jump = mode == 2
        previous = self.step.copy()
        self.jump = np.where(
            jump, 8 if self.robust else 12, np.maximum(0, self.jump - 4)
        )
        cap = CAPS[a % 3]
        turn = np.clip(self.bearing, -cap, cap)
        direction = self.delta - turn * 0.55
        side = np.sign(self.bearing) * np.where(
            mode == 3, -45, np.where(mode == 4, 45, 0)
        )
        motion = np.where(mode == 0, 0.15 * self.speed, 0.28 * self.speed + 0.72 * 0.86)
        blocked = (self.step <= motion) & (self.jump <= 4) & (mode > 0)
        motion[blocked] = 0
        self.hits += blocked
        ds = motion * np.cos(np.radians(direction - side))
        cross = motion * np.sin(np.radians(direction - side))
        dist = np.hypot(self.dist - ds, cross)
        self.step -= ds
        self.step[self.step < 0] = 99
        delta = (
            self.delta - turn + np.degrees(np.arctan2(cross, self.dist - ds)) + 180
        ) % 360 - 180
        self.slow = blocked.astype(float)
        self.speed = motion
        self.age += 1
        self.blind = np.where(
            self.rng.random(self.n) < 0.26, np.minimum(16, self.blind + 4), 0.0
        )
        self.lost = np.where(np.abs(delta) <= 55, 1, self.lost)
        arrived = (dist <= 1.85) & (np.abs(delta) < 9) & (self.jump < 5)
        done = arrived | (self.age >= 34) | (dist < 0.59)
        reward = (
            (self.dist - dist) * 0.77
            - 0.27
            - 0.58 * blocked
            - 0.09 * jump
            - 0.36 * (jump & (self.step > 2.3))
            - 0.002 * np.abs(turn)
            - 0.0025 * np.abs(self.turn - turn)
            + 0.009
            * (np.minimum(80, np.abs(self.delta)) - np.minimum(80, np.abs(delta)))
            - 0.18 * (self.scan & (cap < 18))
            - 0.15 * (mode >= 3)
        )
        if self.robust:
            # Discourage driving into the wrong tree and turning back under uncertainty.
            reward -= 0.32 * ((np.abs(self.delta) > 42) & (mode != 0)) + 0.22 * (
                jump & (previous > 1.7)
            )
            reward -= 0.006 * np.abs(self.turn - turn) + 0.25 * blocked
            reward += 0.06 * (mode == 1)
        self.events = np.stack([done, arrived, arrived & (self.hits == 0), blocked], 1)
        reward += np.where(done, np.where(arrived, 4.0, -4.0), 0.0)
        self.delta, self.dist, self.turn = delta, dist, turn
        stats = np.array(
            [
                done.sum(),
                arrived.sum(),
                (arrived & (self.hits == 0)).sum(),
                blocked.sum(),
            ]
        )
        self.reset(done)
        return (
            torch.tensor(reward, dtype=torch.float32),
            torch.tensor(~done, dtype=torch.float32),
            stats,
        )


def train(folder, updates, seed, init=None, robust=False):
    folder.mkdir(parents=True, exist_ok=False)
    config = {
        "seed": seed,
        "updates": updates,
        "init": str(init) if init else None,
        "batch": 128,
        "horizon": 24,
        "env": "visual_proxy",
        "robust": robust,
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
    env = Batch(n, seed, robust)
    started = time.monotonic()
    best = -float("inf")
    for u in range(1, updates + 1):
        data = []
        with torch.no_grad():
            for _ in range(h):
                x = env.obs()
                logits, v = model(x)
                p = Categorical(logits=logits)
                a = p.sample()
                r, alive, _ = env.step_env(a.numpy())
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
                val = Batch(256, 441, robust)
                active = np.ones(256, bool)
                stats = np.zeros(4)
                for _ in range(34 if robust else 48):
                    act = model(val.obs())[0].argmax(1)
                    added = val.step_env(act.numpy())[2]
                    stats += val.events[active].sum(0) if robust else added
                    active &= ~val.events[:, 0]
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
    parser.add_argument("--robust", action="store_true")
    args = parser.parse_args()
    train(args.folder, args.updates, args.seed, args.init, args.robust)
