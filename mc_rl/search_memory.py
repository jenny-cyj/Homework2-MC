"""Short-range visual search for U2. No world map, labels or simulator handles."""

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from mc_rl.adaptive_aim import AdaptiveAim
from mc_rl.dynamic_day import DynamicPolicy
from mc_rl.unified_skills import Proposal, Status
from mc_rl.woodland_v4 import angle


@dataclass(frozen=True)
class View:
    tick: int
    x: float
    y: float
    z: float
    yaw: float

    @classmethod
    def here(cls, s, yaw=None):
        return cls(
            s["ticks"], s["x"], s["y"], s["z"], angle(s["yaw"] if yaw is None else yaw)
        )

    def near(self, s, age, radius, height=1.6):
        return (
            0 <= s["ticks"] - self.tick <= age
            and abs(s["y"] - self.y) < height
            and math.hypot(s["x"] - self.x, s["z"] - self.z) < radius
        )


def heading(s, u):
    # MineRL's 512-square capture has a horizontal FOV of 130 degrees.
    return angle(
        s["yaw"] + math.degrees(math.atan(2 * math.tan(math.radians(65)) * (u - 0.5)))
    )


def foliage(pov):
    """Elevated foliage suggests a viewpoint. It is never a log detection."""
    band = pov[80:248:2, ::2].astype(np.int16)
    r, g, b = band.transpose(2, 0, 1)
    leaves = ((g > 28) & (g > 1.17 * r) & (g > 1.55 * b) & (g < 166)).astype(np.uint8)
    leaves = cv2.morphologyEx(leaves, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(leaves)
    choices = []
    for x, y, w, h, n in stats[1:]:
        if n < 48 or w < 6 or h < 6 or y + h < 31 or w > 160 or n < 0.24 * w * h:
            continue
        u = (x + w * 0.5) / 256
        choices.append((min(n, 600) / (1 + 4 * abs(u - 0.5)), u))
    return choices


def crown(pov):
    choices = foliage(pov)
    return max(choices)[1] if choices else None


def competing_canopies(pov, s):
    """Two similarly strong, well-separated clusters cannot identify one trunk."""
    choices = sorted(foliage(pov), reverse=True)
    if len(choices) < 2:
        return False
    score, u = choices[0]
    return any(
        other >= 0.65 * score and abs(angle(heading(s, v) - heading(s, u))) >= 48
        for other, v in choices[1:]
    )


def turn(delta):
    return ("turn_right" if delta > 0 else "turn_left") + (
        "_big" if abs(delta) > 40 else ""
    )


class SearchMemory:
    def __init__(self):
        self.views = deque(maxlen=64)
        self.failed = deque(maxlen=20)
        self.last = {}
        self.tries = {}
        self.travel = None
        self.focus = None
        self.pending = None
        self.recovered = None
        self.wood_fallback = False
        self.local_views = deque(maxlen=6)

    def remember(self, kind, s, box):
        yaw = heading(s, box[0])
        self.last[kind] = View.here(s, yaw)
        self.tries[kind] = 0
        self.travel = self.focus = self.recovered = None

    def avoid(self, kind, s, yaw):
        self.failed.append((kind, View.here(s, yaw)))
        self.last.pop(kind, None)
        self.travel = self.focus = self.recovered = None

    def blocked(self, kind, s, yaw):
        return any(
            k == kind and v.near(s, 192, 4.5) and abs(angle(v.yaw - yaw)) < 32
            for k, v in self.failed
        )

    def recheck(self, kind, s):
        v = self.last.get(kind)
        if not v or not v.near(s, 52 if kind == "hunt" else 40, 3):
            return None
        n = self.tries[kind]
        if n >= 2:
            self.avoid(kind, s, v.yaw)
            return None
        self.tries[kind] += 1
        delta = angle(v.yaw - s["yaw"])
        if abs(delta) > 65:
            return None
        # Reinspect the last bearing, then a small adjacent patch. The current
        # detector must still confirm it before a pursuit or cut can resume.
        action = turn(delta) if abs(delta) > 8 else ("noop" if n == 0 else "turn_right")
        return Proposal(action, "local_check")

    def plan(self, kind, s, pov, level, log):
        yaw = s["yaw"]
        current = View.here(s)
        self.views.append((kind, current))
        views = [v for k, v in self.views if k == kind and v.near(s, 160, 3.5)]

        def new_view(a):
            return all(abs(angle(v.yaw - a)) >= 48 for v in views)

        log.update(views=len(views))
        if level == "block":
            self.avoid(kind, s, yaw)
        # A jump on a terrace can change eye height by more than one block.
        # Only actual stagnation invalidates a promising elevated patch.
        static = [v for v in views if v.near(s, 64, 1.2)]
        stalled = len(static) >= 7
        if stalled:
            log["saturated"] = True
            self.focus = None
        if kind == "wood" and not stalled and level != "block" and abs(s["pitch"]) < 3:
            u = crown(pov)
            if u is not None:
                aim = heading(s, u)
                if not self.blocked(kind, s, aim) and not self.blocked("crown", s, aim):
                    if self.focus is None:
                        self.focus = View.here(s, aim)
                    if self.focus.near(s, 144, 24, height=4):
                        log.update(bearing=round(aim, 1))
                        delta = angle(aim - yaw)
                        self.travel = None
                        # Adjacent leaves can merge. Hold the confirmed trunk
                        # bearing briefly if the canopy centroid drifts a little.
                        if (
                            self.recovered
                            and self.recovered.near(s, 64, 8)
                            and abs(angle(self.recovered.yaw - yaw)) < 10
                            and abs(delta) < 20
                        ):
                            log["steady"] = True
                            return Proposal("forward_jump", "viewpoint")
                        if abs(delta) > 11:
                            return Proposal(turn(delta), "check_crown")
                        return Proposal("forward_jump", "viewpoint")
                    # A failed canopy is weaker evidence than a visible trunk.
                    self.failed.append(("crown", View.here(s, aim)))
                    self.focus = None
        if self.travel:
            k, origin = self.travel
            if (
                k == kind
                and origin.near(s, 56, 7)
                and abs(angle(yaw - origin.yaw)) < 20
            ):
                return Proposal("forward_jump", "relocate")
            self.travel = None
        # If already scanned from a similar position, skip directions looking
        # back into the last panorama. Forward proposals still pass through N2.
        if stalled and level != "block":
            self.travel = kind, current
            return Proposal("forward_jump", "relocate")
        recent = [v for k, v in self.views if k == kind and v.near(s, 144, 10, 3)]
        directions = {round(v.yaw / 60) % 6 for v in recent}
        if (
            len(directions) >= 4
            and len(recent) >= 8
            and not self.blocked(kind, s, yaw)
            and level != "block"
        ):
            self.travel = kind, current
            return Proposal("forward_jump", "relocate")
        for delta in (60, -60):
            if new_view(yaw + delta) and not self.blocked(kind, s, yaw + delta):
                return Proposal(turn(delta), "scan")
        if self.blocked(kind, s, yaw):
            sign = -1 if self.blocked(kind, s, yaw + 60) else 1
            return Proposal(turn(60 * sign), "change_side")
        self.travel = kind, current
        return Proposal("forward_jump", "relocate")


class SearchPolicy(DynamicPolicy):
    """Only change uncommitted searches, never the final safety arbitration."""

    def reset(self):
        super().reset()
        self.search = SearchMemory()

    def _stop(self, s, status, reason):
        kind = self.active
        if reason in ("swim", "air", "lava", "damage", "shelter") or self.rescue:
            self.search = SearchMemory()
        elif kind in ("hunt", "mine", "wood"):
            v = self.search.last.get(kind)
            if status in (Status.FAILED, Status.BLOCKED) and v and v.near(s, 120, 4):
                self.search.avoid(kind, s, v.yaw)
            elif status == Status.SUCCESS:
                self.search.last.pop(kind, None)
        if kind == "wood":
            self.search.wood_fallback = False
            self.search.local_views.clear()
        super()._stop(s, status, reason)

    def _propose(self, skill, pov, s):
        kind = self.active
        memory = self.search
        # A one-frame opportunity can vanish on its confirmation view.
        # Give it one extra stationary observation, never a synthetic box.
        pending, memory.pending = memory.pending, None
        if self.hold and self.opportunities.boxes:
            memory.pending = View.here(s)
        elif (
            pending
            and pending.near(s, 8, 0.35)
            and kind == "explore"
            and abs(angle(pending.yaw - s["yaw"])) < 5
            and abs(s["pitch"]) <= 10
            and self.nav_log["level"] == "clear"
            and not self.withdrawing
        ):
            self.nav_log["search"] = {"reason": "lost_candidate"}
            return Proposal("noop", "local_check")
        c = skill.controller if kind == "wood" else None
        if c:
            # Do not disturb U2's scan/walk counters in an ambiguous grove.
            # Keep the fallback for this skill so we cannot alternate planners.
            if (
                not memory.wood_fallback
                and c.column is None
                and not c.relocating
                and not c.second_turn
                and abs(s["pitch"]) < 3
                and (
                    (c.heading is None and competing_canopies(pov, s))
                    or sum(v.near(s, 80, 2) for v in memory.local_views) >= 4
                )
            ):
                memory.wood_fallback = True
                memory.last.pop("wood", None)
                memory.travel = memory.focus = memory.recovered = None
            if memory.wood_fallback:
                self.nav_log["search"] = {"reason": "wood_fallback"}
                return super()._propose(skill, pov, s)
        if c and not c.column and not c.relocating and not c.second_turn:
            # The search planner owns the scan/walk cycle. Woodland still
            # checks every new frame, including during a relocation.
            c.scans = c.walk = 0
            if c.heading is None:
                c.since_log = 0
        p = super()._propose(skill, pov, s)
        if (
            kind not in ("wood", "mine", "explore", "hunt")
            or self.hold
            or self.withdrawing
        ):
            return p
        if p.status != Status.RUNNING or s["air"] < 292 or s["damage_recent"] >= 1:
            return p
        if c and p.phase == "recover":
            memory.avoid(kind, s, s["yaw"])
        if p.target is not None:
            # A small patch clipped by the bottom edge at level pitch can
            # belong to the ground immediately underfoot. Do not displace a
            # recent treetop cue with it, especially while stepping uphill.
            if (
                c
                and c.column is None
                and p.phase in ("aim", "approach")
                and abs(s["pitch"]) < 3
                and p.target[1] > 0.82
                and p.target[2] < 0.15
                and p.target[1] + p.target[3] * 0.5 >= 0.97
                and memory.focus
                and memory.focus.near(s, 96, 20, 4)
                and crown(pov) is not None
            ):
                c.clear_target()
                self.nav_log["search"] = {"reason": "ground_patch"}
                return memory.plan(
                    kind, s, pov, self.nav_log["level"], self.nav_log["search"]
                )
            if p.phase in (
                "aim",
                "approach",
                "track",
                "close_in",
                "strike",
                "cooldown",
            ):
                if (
                    c
                    and c.column is None
                    and memory.blocked(kind, s, heading(s, p.target[0]))
                ):
                    c.clear_target()
                    # Mark this view too. Otherwise the very next sweep can
                    # reverse into the rejected view and oscillate indefinitely.
                    self.nav_log["search"] = {"reason": "cooldown"}
                    return memory.plan(
                        kind, s, pov, self.nav_log["level"], self.nav_log["search"]
                    )
                # Edge detections from two trees can exchange priority while
                # turning. A stationary trunk cannot jump across the panorama.
                old = memory.last.get(kind)
                if (
                    c
                    and c.column is None
                    and old
                    and old.near(s, 16, 1.9)
                    and abs(angle(heading(s, p.target[0]) - old.yaw)) > 44
                    and p.target[2] < 0.23
                    and self.nav_log["level"] != "block"
                ):
                    check = memory.recheck(kind, s)
                    if check:
                        c.clear_target()
                        memory.local_views.append(View.here(s))
                        c.heading = old.yaw
                        self.nav_log["search"] = {
                            "reason": "switch",
                            "tries": memory.tries[kind],
                        }
                        return check
                memory.remember(kind, s, p.target)
                if (
                    c
                    and c.column is None
                    and p.phase == "approach"
                    and p.target[2] < 0.17
                ):
                    delta = angle(memory.last[kind].yaw - s["yaw"])
                    if abs(delta) > 33:
                        self.nav_log["search"] = {
                            "reason": "edge",
                            "bearing": round(memory.last[kind].yaw, 1),
                        }
                        c.approach_from = None
                        return Proposal(turn(delta), "local_aim", p.target)
            return p
        if abs(s["pitch"]) > 10:
            return p
        level = self.nav_log["level"]
        if (
            kind == "mine"
            and p.phase == "recheck"
            or c
            and c.heading is not None
            and c.column is None
            and p.phase in ("aim", "approach")
            or kind == "hunt"
            and p.phase == "survey"
        ):
            # After a local look, a trunk may still be too small for YOLO.
            # If fresh foliage agrees with the last bearing, take a new view
            # instead of sweeping to another tree. No target or attack here.
            old = memory.last.get(kind)
            if (
                c
                and old
                and old.near(s, 24, 2)
                and memory.tries[kind] == 1
                and abs(s["pitch"]) < 3
                and level == "clear"
                and abs(angle(old.yaw - s["yaw"])) <= 15
            ):
                u = crown(pov)
                if u is not None and abs(angle(heading(s, u) - old.yaw)) <= 20:
                    c.clear_target()
                    memory.recovered = memory.last.pop(kind)
                    self.nav_log["search"] = {"reason": "canopy_recheck"}
                    return memory.plan(kind, s, pov, level, self.nav_log["search"])
            check = memory.recheck(kind, s)
            if check:
                if c:
                    memory.local_views.append(View.here(s))
                    c.approach_from = None
                self.nav_log["search"] = {"reason": "lost", "tries": memory.tries[kind]}
                return check
            if c:
                c.clear_target()
                p = Proposal("turn_right_big", "scan")
        if kind == "mine" or p.phase not in ("scan", "survey", "explore"):
            return p
        if c and (c.relocating or c.second_turn):
            return p
        if kind == "explore":
            skill.scans = skill.walk = 0
        if kind == "hunt" and p.phase != "survey":
            return p
        log = self.nav_log["search"] = {}
        plan = memory.plan(kind, s, pov, level, log)
        log["reason"] = plan.phase
        return plan


class SearchDay(SearchPolicy, AdaptiveAim):
    pass
