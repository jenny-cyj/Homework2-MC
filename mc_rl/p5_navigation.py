"""Opt-in local wood/coal skill. RGB, relative motion and standard life/inventory only."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch

from mc_rl.coal_scan import observe_with_far
from mc_rl.day_navigation import Step, WaterState
from mc_rl.day_vision import DayVision
from mc_rl.features import snapshot
from mc_rl.graded_agent import grade
from mc_rl.occlusion_review import oak_proposals
from mc_rl.search_memory import foliage
from mc_rl.static_policy import KEYS, features
from mc_rl.terrain_observation import observe
from mc_rl.visual_tracking import MaskStream, iou
from mc_rl.woodland_v4 import angle

F = 256 / math.tan(math.radians(65))
W = Path(__file__).resolve().parents[1] / "weights"


def norm(box):
    x, y, r, b = box
    return [(x + r) / 1024, (y + b) / 1024, (r - x) / 512, (b - y) / 512]


def bearing(u):
    return math.degrees(math.atan((u * 512 - 256) / F))


def bark(pov):
    """Local spruce/oak grain check. Reject dirt and horizontal grass ledges."""
    a = pov[220:292, 220:292].astype(np.int16)
    r, g, b = a.transpose(2, 0, 1)
    oak = (
        (r > 17)
        & (r > g * 1.12)
        & (g > r * 0.56)
        & (g > b * 1.27)
        & (b < r * 0.58)
        & ((g >= r * 0.75) | (b < r * 0.36))
    )
    dx = np.abs(np.diff(r, axis=1)).mean()
    dy = np.abs(np.diff(r, axis=0)).mean()
    birch = (r > 80) & (np.ptp(a, axis=2) < 37) & (g > b)
    return bool(
        (oak.mean() > 0.44 and dx > dy * 1.02) or (birch.mean() > 0.58 and r.std() > 16)
    )


def jungle_bark(pov):
    """Back up missed detections on warm, horizontally striped jungle logs.
    Require an elongated patch containing both wood and green occlusion.
    """
    r, g, b = pov.astype(np.int16).transpose(2, 0, 1)
    mask = (
        (r >= 20)
        & (r <= 155)
        & (g > r * 0.72)
        & (g < r * 0.87)
        & (b < r * 0.38)
        & (b > r * 0.21)
    )
    green = (g > 1.3 * r) & (g > 1.5 * b) & (g > 22)
    close = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)
    )
    for x, y, w, h, n in cv2.connectedComponentsWithStats(close)[2][1:]:
        if n < 500 or w < 14 or h < 1.1 * w or y >= 300 or y + h <= 200:
            continue
        sl = np.s_[y : y + h, x : x + w]
        a, m = r[sl], mask[sl]
        if m.mean() < 0.18 or green[sl].mean() < 0.08:
            continue
        dx = np.abs(np.diff(a, axis=1))[m[:, :-1] & m[:, 1:]]
        dy = np.abs(np.diff(a, axis=0))[m[:-1] & m[1:]]
        if min(dx.size, dy.size) < 60 or dy.mean() < max(3.0, 1.28 * dx.mean()):
            continue
        yy, xx = np.where(m)
        center = x + np.median(xx)
        yield [center / 512, (y + np.median(yy)) / 512, min(w, 2 * h) / 512, h / 512]


def short_spruce(pov):
    """Dark spruce grain immediately under low green foliage, before attacking."""
    a = pov[180:360, 148:364].astype(np.int16)
    r, g, b = a.transpose(2, 0, 1)
    m = (
        (r > 9)
        & (r < 110)
        & (g > r * 0.52)
        & (g < r * 0.72)
        & (b < 0.36 * r)
        & (b > 0.13 * r)
    ).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    green = (g > 1.13 * r) & (g > 1.24 * b) & (g > 7)
    for x, y, w, h, n in cv2.connectedComponentsWithStats(m)[2][1:]:
        if n < 45 or min(w, h) < 6 or w > 2.4 * h or n < 0.25 * w * h or y < 25:
            continue
        leaves = green[y - 25 : y, max(0, x - 10) : x + w + 10]
        if leaves.mean() > 0.22:
            yield norm([148 + x, 180 + y, 148 + x + w, 180 + y + h])


def coal_center(pov):
    patch = pov[236:276, 236:276].astype(np.int16)
    y = patch.mean(2)
    dark = y < 0.7 * np.median(y)
    return bool(
        (np.ptp(patch, axis=2) < 7).mean() > 0.93
        and 0.065 < dark.mean() < 0.34
        and cv2.connectedComponents(dark.astype(np.uint8))[0] > 4
    )


def dirt(pov):
    r, g, b = pov[216:296, 216:296].astype(float).transpose(2, 0, 1)
    return bool(
        (
            (r > 27) & (g < 0.75 * r) & (g > 0.62 * r) & (b > 0.37 * r) & (b < 0.62 * r)
        ).mean()
        > 0.48
    )


def step_hint(pov):
    q = pov[294:446, 230:282].astype(np.int16)
    r, g, b = q.transpose(2, 0, 1)
    m = (r > g * 1.18) & (g > b * 1.1) & (r > 38)
    return bool((m.mean(1) > 0.6).sum() > 14)


class Navigator:
    """Instantiate once per resource request. The caller handles termination and timeout."""

    def __init__(self, item, arm, model):
        self.item = item
        self.wood = item == "wood"
        self.arm = arm
        self.sam = arm.endswith("sam")
        self.actor = (
            torch.jit.load(str(model), map_location="cpu").eval() if model else None
        )
        self.trunk = (
            DayVision(W / "trunk.torchscript", device="cpu") if self.wood else None
        )
        self.water = WaterState()
        self.last_pose = self.heading = self.stream = None
        self.t = self.hits = self.until = self.jumps = self.misses = 0
        self.last_seen = -999
        self.goal_kind = None
        self.stride = []
        self.camera = [0.0, 0.0]
        self.last_turn = 0.0
        self.cut = -1
        self.blocked = 0
        self.avoid = 0
        self.trace = {}
        self.history = []
        self.range = 7.0
        self.travel = 0.0
        self.cues = 0
        self.skip = -1
        self.brake = -99
        self.banned = []
        self.scan_until = -1
        self.sweep = 0.0
        self.coast = False

    def find(self, pov, s):
        options = []
        yaw = s["yaw"]
        self.banned = [(h, t) for h, t in self.banned if self.t < t]

        def allowed(d):
            return all(abs(angle(yaw + d - h)) > 38 for h, t in self.banned)

        def add(box, conf, kind):
            u, v, w, h = box[:4]
            d = bearing(u)
            if not allowed(d):
                return
            err = (
                abs(angle(yaw + d - self.heading))
                if self.heading is not None
                else 180.0
            )
            rank = (
                conf + 0.9 * min(w, 0.22) - 0.004 * abs(d) + 0.54 * max(0, 1 - err / 26)
            )
            options.append((rank, list(map(float, box[:4])), kind))

        if self.wood:
            # Very close trunks can fill the view and leave no bounding box.
            if self.t < self.scan_until and bark(pov) and not dirt(pov):
                add([0.5, 0.5, 0.5, 0.7], 0.95, "grain")
            for b in self.trunk.candidates(pov, 0.17):
                if b[2] > 2 * b[3] or b[1] > 0.81 or b[1] < 0.12:
                    continue
                add(b, b[-1], "yolo")
            for b in oak_proposals(pov):
                if b[1] < 350 and b[3] > 140:
                    add(norm(b), 0.44, "oak")
            if not options:
                for b in jungle_bark(pov):
                    add(b, 0.52, "vine")
            if not options and self.goal_kind in ("canopy", "spruce"):
                for b in short_spruce(pov):
                    add(b, 0.50, "spruce")
        else:
            k, p = observe_with_far(pov)
            if k == "raw":
                add(norm(p[0][1]), 0.9, "ore")
                # After repeated raw matches, a zoomed crop can jump sideways along a
                # vein. Keep the previously centered texture if it is still visible.
                if (
                    self.hits >= 3
                    and self.goal_kind == "ore"
                    and self.travel >= 2.85
                    and self.t - self.last_seen <= 4
                    and self.heading is not None
                    and abs(angle(yaw - self.heading)) < 16
                    and abs(bearing(norm(p[0][1])[0])) < 38
                    and coal_center(pov)
                ):
                    self.trace["vein_center"] = True
                    return [0.5, 0.5, 40 / 512, 40 / 512], "ore"
            elif k != "none" and self.t > self.skip:
                if "box" in p:
                    box = norm(p["box"])
                else:
                    x, y = p["point"]
                    box = [x / 512, y / 512, 0.04, 0.04]
                # Confirm a small centered cue with a second scale. Zoom never authorizes attack.
                if self.cues and abs(box[0] - 0.5) < 0.15:
                    from mc_rl.coal_vision import detect_filtered

                    zoom = cv2.resize(
                        pov[128:384, 128:384],
                        (512, 512),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    hits = detect_filtered(zoom)
                    if hits:
                        b = norm(hits[0][1])
                        b = [0.25 + b[0] / 2, 0.25 + b[1] / 2, b[2] / 2, b[3] / 2]
                        if math.dist(b[:2], box[:2]) < 0.065:
                            add(b, 0.56, "zoom")
                if not options:
                    add(box, 0.26, "cue")
        # SAM follows the last independently observed patch. It cannot authorize a cut.
        prior = None
        if self.sam and self.stream is not None and self.t - self.last_seen <= 12:
            prior = self.stream.advance(pov)
            if prior and max(prior[2:]) < 0.92:
                self.trace["mask"] = prior
                options = [(v + 0.38 * iou(b, prior), b, k) for v, b, k in options]
                if (
                    not options
                    and abs(angle(yaw + bearing(prior[0]) - self.heading)) < 19
                ):
                    add(prior, 0.28, "sam")
        if options:
            _, box, k = max(options, key=lambda r: r[0])
            if (
                self.sam
                and k not in ("sam", "cue")
                and (not prior or iou(prior, box) < 0.12)
            ):
                self.stream = MaskStream()
                self.trace["mask"] = self.stream.advance(pov, box)
                self.trace["prompt"] = True
            return box, k
        if (
            self.wood
            and self.t >= self.scan_until
            and (self.heading is None or self.t - self.last_seen >= 12)
        ):
            greens = sorted(
                (e for e in foliage(pov) if allowed(bearing(e[1]))), reverse=True
            )
            if greens and greens[0][0] > 55:
                return [greens[0][1], 0.4, 0.03, 0.05], "canopy"
        return None, "missing"

    def issue(self, phase, keys=(), yaw=0.0, pitch=0.0, duration=4):
        self.trace.update(phase=phase)
        self.stride = keys
        self.camera = [
            float(np.clip(pitch / duration, -5, 5)),
            float(np.clip(yaw / duration, -7, 7)),
        ]
        self.until = self.t + duration
        self.last_turn = self.camera[1]

    def harvest(self, pov, s):
        age = self.t - self.cut
        self.trace.update(age=age)
        low = self.wood and self.goal_kind == "spruce"
        hold = (
            104 if low else 76 if self.goal_kind == "vine" else 64 if self.wood else 48
        )
        if age == 0:
            self.rounding = 0
            self.coast = self.wood and self.range <= 1.25 and self.goal_kind != "vine"
        if low and age < 28:
            # Approach the visible base while clearing the overhanging leaves.
            self.issue("understory", ["attack", "forward"], 0, 8 - s["pitch"])
        elif age < hold:
            self.issue("cut", ["attack"])
        elif low and age < hold + 36:
            # Leaves often still fence in the dropped log.
            self.issue("clear_pickup", ["attack", "forward"], 0, 10 - s["pitch"])
        elif age < hold + 12 and self.coast:
            self.issue("wait_drop")
        elif age < hold + 8:
            self.issue(
                "pickup",
                ["forward", "jump"]
                if age >= hold + 4 and self.trace["speed"] < 0.16
                else ["forward"],
            )
        elif (
            self.wood
            and age >= hold + 12
            and age < hold + 36
            and (self.coast or self.trace["speed"] < 0.25 or self.rounding)
        ):
            # A dropped log can bounce onto the far side of the stump.
            # Travel around one side, then turn back toward the original line.
            # Each stride still goes through plan() and the terrain gate.
            if not self.rounding:
                self.rounding = age
            dt = age - self.rounding
            keys = ["right"] if dt < 8 else ["forward"] if dt < 16 else ["left"]
            self.issue("around", keys, 0, 8 - s["pitch"])
        elif age < hold + 20:
            self.issue("collect", ["forward"])
        else:
            self.cut = -1
            self.hits = 0
            self.heading = self.stream = None
            self.issue("check", [], 0, -s["pitch"])

    def navigate(self, s, delta, dist, kind, seen, slow, step, speed):
        jump = self.t - self.jumps >= 12 and (slow or step)
        aim = abs(delta)
        keys = []
        yaw = delta
        if self.arm == "rule":
            if aim < 25:
                keys = ["forward"] + (["jump"] if jump else [])
        elif self.arm == "p3":
            if aim < 32:
                a = math.radians(delta)
                goal = np.array([[dist * math.sin(a), dist * math.cos(a)]])
                x = features(
                    goal,
                    np.array([[0.0, speed]]),
                    np.array([[0.0, float(speed > 0.1)]]),
                    np.array([1.2 if step or slow else 99.0]),
                    np.array([int(self.t - self.jumps < 12)]),
                    np.array([int(slow)]),
                    np.array([[[8.0, 9.0, 12.0, 13.0]] * 2]),
                )
                logits, _ = self.actor(torch.from_numpy(x))
                act = int(logits.argmax())
                keys = KEYS[act % 5].split() + (["jump"] if act >= 5 else [])
                self.trace.update(policy=True, features=x[0].tolist(), action=act)
        else:
            from mc_rl.p5_policy import command

            keys, yaw = command(self, delta, dist, kind, seen, slow, step, speed)
        if "jump" in keys:
            self.jumps = self.t
        self.issue(
            "scan" if kind == "scan" else "approach" if seen else "relock",
            keys,
            yaw,
            -s["pitch"],
        )

    def plan(self, pov, s):
        self.trace = {"decision": True}
        pose = Step.here(s)
        prev = self.last_pose
        self.last_pose = pose
        speed = pose.distance(prev) if prev else 0
        slow = bool(prev and "forward" in self.stride and speed < 0.18)
        self.blocked = (
            self.blocked + 1 if slow else (0 if speed > 0.22 else self.blocked)
        )
        terrain = observe(pov, s, pose, prev, self.water, 1.8, rgb=True, lava_rgb=True)
        level, risk = grade(terrain, pose)
        self.trace.update(risk=risk, level=level, speed=speed)
        if terrain.mode == "water" or s["air"] < 300:
            self.cut = -1
            return self.issue("swim", ["forward", "jump"], 0, -s["pitch"])
        # Tilt up to cut from a standstill. Level the camera before any pickup motion.
        if risk == "blind" and (self.t - self.brake <= 8 or self.cut >= 0):
            if self.cut >= 0 and self.t - self.cut < (64 if self.wood else 48):
                return self.harvest(pov, s)
            if self.cut >= 0 or self.t - self.brake > 4:
                return self.issue("level", [], 0, -s["pitch"])
            self.stationary = True
        else:
            self.stationary = False
        if self.avoid or (level in ("block", "emergency") and not self.stationary):
            if not self.avoid:
                self.avoid = 3
                self.sign = 1 if terrain.clearer == "right" else -1
            self.avoid -= 1
            self.heading = self.stream = None
            self.cut = -1
            return self.issue("avoid", [], self.sign * 28, -s["pitch"])
        if self.cut >= 0:
            return self.harvest(pov, s)
        self.travel += speed
        if self.blocked >= 3 and not self.stationary:
            self.banned.append((s["yaw"], 96 + self.t))
            self.scan_until = self.t + 36
            self.blocked = 0
            self.heading = self.stream = None
            return self.issue("unstick", [], 28, -s["pitch"])
        box, k = self.find(pov, s)
        seen = k in ("yolo", "oak", "ore", "grain", "spruce", "vine")
        if k == "cue":
            self.cues += 1
            if self.cues >= 4:
                self.skip = self.t + 24
                self.cues = 0
                self.heading = None
                box, k = None, "missing"
        elif k != "zoom":
            self.cues = 0
        self.trace.update(source=k, box=box)
        if box:
            self.sweep = 0
            u, v, w, h = box
            delta = bearing(u)
            if self.heading is None or abs(angle(s["yaw"] + delta - self.heading)) > 26:
                self.hits = 0
                self.travel = 0.0
            if k != "sam":
                self.last_seen = self.t
            self.heading = s["yaw"] + delta
            self.goal_kind = k
            self.hits += int(seen)
            self.range = max(
                0.7, min(14, F / (512 * w * math.cos(math.radians(delta)) ** 2))
            )
            if k == "canopy":
                self.range = 9.0
            if k in ("zoom", "cue"):
                self.range = 6.0
            if not self.wood:
                self.range = min(10.0, self.range * 1.9)
            if (
                seen
                and self.hits >= 2
                and abs(delta)
                < (15 if k == "ore" and self.hits >= 3 and w >= 0.158 else 10)
                and (not self.jumps or self.t - self.jumps >= 10)
            ):
                close = (
                    (
                        w >= 0.118
                        and h >= 0.15
                        or self.stationary
                        or (
                            k == "spruce"
                            and (v > 0.548 and h >= 0.025 or self.t - self.brake <= 8)
                        )
                    )
                    if self.wood
                    else (
                        self.trace.get("vein_center", False)
                        or w >= 0.158
                        and self.travel > 1.3
                        or w >= 0.145
                        and self.travel > 2.4
                        or w > 0.26
                        or self.t - self.brake <= 8
                    )
                )
                if close:
                    target_v = (
                        np.clip(0.50, v - 0.28 * h, v + 0.28 * h)
                        if self.wood and k != "spruce"
                        else v
                    )
                    # A loose trunk box may contain the dirt plinth underneath.
                    # A visible pale trunk above the reticle is a better aim point.
                    if self.wood:
                        col = pov[:, 232:280].astype(np.int16)
                        bright = (
                            (np.ptp(col, axis=2) < 28)
                            & (col[:, :, 0] > 95)
                            & (col[:, :, 2] < col[:, :, 0] + 4)
                        )
                        rows = np.flatnonzero(bright.mean(1) > 0.43)
                        if len(rows) > 28 and rows[-1] < 247 and not bark(pov):
                            target_v = (rows[-1] - min(30, len(rows) // 3)) / 512
                    pitch = bearing(target_v)
                    if (
                        (
                            (
                                abs(delta) > (1.6 if k == "spruce" else 4)
                                or abs(pitch) > (1.6 if k == "spruce" else 5)
                            )
                            and (
                                not self.stationary
                                or (self.wood and s["pitch"] > -50 and pitch < -5)
                            )
                        )
                        or speed > 0.23
                        or (prev and abs(prev.y - pose.y) > 0.12)
                    ):
                        self.brake = self.t
                        return self.issue("align", [], delta, pitch)
                    if self.wood and w > 0.35 and dirt(pov):
                        self.heading = None
                        self.banned.append((s["yaw"], self.t + 52))
                        return self.issue("reject", [], 20, -s["pitch"])
                    if not self.wood and s["hand"] != "wooden_pickaxe":
                        return self.issue("equip", ["equip"])
                    self.cut = self.t
                    return self.harvest(pov, s)
        elif (
            self.heading is not None
            and self.t - self.last_seen <= 16
            and self.goal_kind != "cue"
        ):
            delta = angle(self.heading - s["yaw"])
            self.range = max(0.9, self.range - speed)
        else:
            self.hits = 0
            self.heading = self.stream = None
            if self.stationary:
                return self.issue("level", [], 0, -s["pitch"])
            self.sweep += abs(self.last_turn) * 4
            if self.sweep >= 350:
                self.sweep = 0
                return self.issue("viewpoint", ["forward"], 0, -s["pitch"])
            if self.arm not in ("rule", "p3"):
                return self.navigate(s, 95.0, 12.0, "scan", False, slow, False, speed)
            return self.issue("scan", [], 28.0, -s["pitch"])
        if self.stationary:
            return self.issue("level", [], 0, -s["pitch"])
        self.trace.update(delta=delta, dist=self.range, hits=self.hits)
        if (
            self.wood
            and not dirt(pov)
            and self.hits
            and self.t - self.last_seen < 10
            and self.t - self.jumps >= 10
            and bark(pov)
            and self.range < 1.55
            and (not prev or abs(prev.y - pose.y) < 0.12)
        ):
            self.cut = self.t
            return self.harvest(pov, s)
        if k == "cue":
            return self.issue("verify", [], delta, bearing(v))
        return self.navigate(s, delta, self.range, k, seen, slow, step_hint(pov), speed)

    @torch.inference_mode()
    def __call__(self, obs, env):
        if self.t >= self.until:
            s = snapshot(obs)
            s["ticks"] = self.t
            self.plan(obs["pov"], s)
        else:
            self.trace = dict(self.trace, decision=False)
        cmd = env.action_space.no_op()
        for k in self.stride:
            cmd[k] = "wooden_pickaxe" if k == "equip" else 1
        cmd["camera"] = np.array(self.camera, dtype=np.float32)
        self.t += 1
        return cmd
