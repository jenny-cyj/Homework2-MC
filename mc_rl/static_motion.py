"""Opt-in, one-target visual approach followed by the standard U2 skill runner."""

import numpy as np
import torch

from mc_rl.day_navigation import Step, WaterState
from mc_rl.features import snapshot
from mc_rl.graded_agent import grade
from mc_rl.static_policy import DIRECTIONS, KEYS, features
from mc_rl.static_vision import geometry, local, refresh_walls
from mc_rl.terrain_observation import observe
from mc_rl.woodland_v4 import angle


def pool_mask(pools, dx, dz, vel):
    """Conservative swept player footprint over one macro plus braking room."""
    safe = np.ones(10, dtype=bool)
    if not pools:
        return safe
    # No blind jumps across liquid. Account for coasting from the previous key.
    safe[5:] = False
    delta = DIRECTIONS * 0.95 + 0.25 * vel
    for pool in pools:
        l, r, f, e = pool["rect"]
        for t in (0.25, 0.50, 0.75, 1.0):
            x, z = (delta * t).T
            safe[:5] &= ~(
                (x + dx > l - 0.42)
                & (x + dx < r + 0.42)
                & (z + dz > f - 0.42)
                & (z + dz < e + 0.42)
            )
    return safe


def wood_at_crosshair(pov):
    """Check local bark colour before holding a second attack."""
    r, g, b = pov[248:264, 248:264].astype(np.int16).transpose(2, 0, 1)
    return ((r > g + 6) & (g > b + 5) & (r < 190)).mean() > 0.30


class Approach:
    def __init__(
        self,
        agent,
        item,
        model,
        *,
        finish=True,
        retry_pickup=True,
        adaptive=True,
        follow=True,
        secure=True,
        guard=True,
    ):
        self.guard = guard
        self.secure = secure
        self.last_approach = None
        self.contact = False
        self.finish = finish
        self.follow = follow
        self.adaptive = adaptive
        self.retry_pickup = retry_pickup
        self.retry_at = None
        self.close_at = None
        self.swing = 0
        self.agent, self.item = agent, item
        self.actor = (
            torch.jit.load(str(model), map_location="cpu").eval() if model else None
        )
        self.water = WaterState()
        self.start = self.previous = None
        self.last = np.zeros(2)
        self.t = self.air = 0
        self.trace = {}
        self.retired = False

    def release(self, obs, env, why):
        self.retired = True
        self.trace = {"handoff": why} if why else {}
        if why:
            self.agent.mem.ticks = self.t
        return self.agent(obs, env)

    def harvest(self, obs, env, s, goal):
        # Once in reach, centre over the face and hold the attack. The ordinary
        # U2 fallback handles a failed approach or a missed pickup.
        elapsed = self.t - self.close_at
        if (
            self.retry_pickup
            and self.item == "wood"
            and self.swing >= 80
            and self.retry_at is None
        ):
            self.retry_at = self.t
        if elapsed >= 104 and self.retry_at is None:
            return self.release(obs, env, "missed_cut")
        cmd = env.action_space.no_op()
        if self.item == "coal" and s["hand"] != "wooden_pickaxe":
            cmd["equip"] = "wooden_pickaxe"
        if elapsed % 4 == 0:
            s["ticks"] = self.t
            p = Step.here(s)
            t = observe(
                obs["pov"], s, p, None, self.water, 1.8, rgb=True, lava_rgb=True
            )
            if grade(t, p)[0] != "clear":
                return self.release(obs, env, "safety")
        if self.retry_at is not None:
            # The log can land on the far side of the stump. Clear the lower
            # face before taking a short step into the opening.
            retry = self.t - self.retry_at
            finish_cut = 88 if self.secure else 79
            if retry >= finish_cut + 9:
                return self.release(obs, env, "missed_pickup")
            cmd["camera"] = np.array([np.clip(57 - s["pitch"], -4, 4), 0], np.float32)
            if 16 <= retry < finish_cut:
                if not self.guard or wood_at_crosshair(obs["pov"]):
                    cmd["attack"] = 1
                elif retry < 28:
                    return self.release(obs, env, "no_stump")
            if (
                retry < 2
                and (not self.guard or abs(angle(self.scene["base"] - s["yaw"])) < 12)
            ) or finish_cut <= retry < finish_cut + 5:
                cmd["forward"] = 1
            self.trace = {"phase": "pickup", "goal": goal.tolist()}
            self.t += 1
            return cmd
        offset = goal[0]
        if self.item == "coal" or abs(offset) < 0.29:
            offset = 0.0
        turn = angle(
            self.scene["base"]
            + np.degrees(np.arctan2(offset, max(0.52, goal[1])))
            - s["yaw"]
        )
        if not self.swing:
            cmd["camera"] = np.array([0.0, np.clip(turn, -3, 3)], np.float32)
        if elapsed < 7 and goal[1] > 0.68:
            cmd["forward"] = 1
        if (
            elapsed >= 4
            and (abs(turn) < 4 or self.swing)
            and (self.item == "wood" or s["hand"] == "wooden_pickaxe")
        ):
            cmd["attack"] = 1
            self.swing += 1
        # The opening silhouette can under-estimate range by a full block.
        # Recheck contact during the cut, with a bounded pulse and a
        # displacement stop to avoid holding the key against a solid face.
        if (
            self.secure
            and (not self.guard or self.item == "coal")
            and 24 <= self.swing < 32
            and not self.contact
        ):
            pos = local(s, self.scene["base"])
            if (
                self.last_approach is not None
                and np.linalg.norm(pos - self.last_approach) < 0.035
            ):
                self.contact = True
            else:
                cmd["forward"] = 1
                self.last_approach = pos
        if not self.secure and self.swing >= 68 and self.swing < 74 and goal[1] > 0.45:
            cmd["forward"] = 1
        self.trace = {
            "phase": "cut" if cmd["attack"] else "settle",
            "goal": goal.tolist(),
        }
        self.t += 1
        return cmd

    @torch.inference_mode()
    def __call__(self, obs, env):
        if self.retired:
            return self.release(obs, env, None)
        s = snapshot(obs)
        if self.t == 0:
            self.scene = geometry(obs["pov"], s, self.item, adaptive=self.adaptive)
            if not self.scene:
                return self.release(obs, env, "no_visual_goal")
            self.start = local(s, self.scene["base"])
            self.previous = self.start
            self.walls = self.scene["walls"]
            self.floor = s["y"]
        if (
            s["air"] < 300
            or s["life"] < 20
            or (self.t >= 104 and self.close_at is None)
        ):
            return self.release(obs, env, "interrupt")
        base = self.scene["base"]
        pos = local(s, base)
        dx, dz = pos - self.start
        goal = self.scene["goal"] - np.array([dx, dz])
        if self.close_at is not None:
            return self.harvest(obs, env, s, goal)
        if self.t % 4 == 0:
            s["ticks"] = self.t
            p = Step.here(s)
            terrain = observe(
                obs["pov"], s, p, None, self.water, 1.8, rgb=True, lava_rgb=True
            )
            level, reason = grade(terrain, p)
            pools = self.scene["pools"]
            # A distant or lateral patch need not veto every direction. Only a
            # measured pool can use the more restrictive swept-volume mask.
            mapped = any(p["kind"] == reason for p in pools)
            if level != "clear" and not mapped:
                return self.release(obs, env, reason)
            step = min([f - dz for f in self.scene["steps"] if f > dz + 0.05] + [99])
            if (
                self.finish
                and goal[1] < 1.45
                and abs(goal[0]) < 0.86
                and step > 4
                and self.air == 0
            ):
                self.close_at = self.t
                return self.harvest(obs, env, s, goal)
            if not self.finish and goal[1] < 1.42 and step > 4 and self.air == 0:
                return self.release(obs, env, "near")
            if goal[1] < 0.35:
                return self.release(obs, env, "contact")
            rects = np.array([[8.0, 9.0, 12.0, 13.0]] * 2)
            if (
                self.follow
                and self.t
                and not pools
                and abs(s["y"] - self.floor) < 0.02
                and abs(angle(base - s["yaw"])) < 0.1
                and abs(s["pitch"]) < 0.1
            ):
                self.walls = refresh_walls(
                    obs["pov"], pos, self.start, goal[1], self.walls
                )
            for j, (l, r, f, e) in enumerate(self.walls):
                if e - dz > -0.32:
                    rects[j] = l - dx, r - dx, f - dz, e - dz
            vel = pos - self.previous
            slow = float(self.t > 0 and np.linalg.norm(vel) < 0.32)
            x = features(
                goal[None],
                vel[None],
                self.last[None],
                np.array([step]),
                np.array([self.air]),
                np.array([slow]),
                rects[None],
            )
            if self.actor:
                logits, _ = self.actor(torch.from_numpy(x))
                prob = logits[0].softmax(0).numpy()
                a = int(prob.argmax())
            else:
                # Shared perception/interaction control: head toward the
                # object, jump facing a rise, try a flank after a stall.
                side = 0 if abs(goal[0]) < 0.48 else (1 if goal[0] < 0 else 2)
                if slow:
                    side = 1 if -rects[0, 0] < rects[0, 1] else 2
                a = side + (5 if step < 2 and not self.air else 0)
                prob = np.eye(10)[a]
            requested = a
            safe = pool_mask(pools, dx, dz, vel)
            if not safe.any():
                return self.release(obs, env, "no_safe_stride")
            if not safe[a]:
                if self.actor:
                    a = int(np.argmax(np.where(safe, prob, -1)))
                else:
                    a = int(np.argmax(np.where(safe[:5], DIRECTIONS @ goal, -np.inf)))
            self.keys = KEYS[a % 5].split()
            if a >= 5:
                self.keys.append("jump")
                self.air = 3
            self.last = DIRECTIONS[a % 5]
            self.previous = pos
            self.trace = {
                "phase": "navigate",
                "action": a,
                "requested": requested,
                "masked": np.where(~safe)[0].tolist(),
                "features": x[0].tolist(),
                "probabilities": prob.tolist(),
                "goal": goal.tolist(),
                "step": step,
                "obstacles": rects.tolist(),
                "perception": self.scene if self.t == 0 else None,
            }
            self.air = max(0, self.air - 1)
        cmd = env.action_space.no_op()
        for key in self.keys:
            cmd[key] = 1
        cmd["camera"] = np.array(
            [0.0, np.clip(angle(base - s["yaw"]), -1.25, 1.25)], np.float32
        )
        self.t += 1
        return cmd
