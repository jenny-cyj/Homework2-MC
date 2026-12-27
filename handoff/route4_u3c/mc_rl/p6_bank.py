"""A single dry turn back from a short shoreline cut, under the same bore clock."""

import math

import numpy as np

from mc_rl.p6_bore import _warning
from mc_rl.woodland_v4 import angle


def _distant_water(pov):
    # Require open daylight above a blue band, with no water below it.
    # Darkness, an underwater tint and ceiling leaks are not bank views.
    r, g, b = pov[::4, ::4].astype(np.int16).transpose(2, 0, 1)
    sky = (b > 180) & (g > 132) & (b > r + 25)
    wet = (b > g + 26) & (b > r + 37) & (4 * g < 3 * b) & ((r < 100) | (2 * g < b))
    return bool(
        sky[:46].mean() > 0.06
        and wet[24:68, 18:-18].mean() > 0.025
        and wet[72:].mean() < 0.002
    )


def _dry(s, land):
    return (
        land.mode == "land"
        and not (land.hot or land.open_below or land.path or land.wide)
        and land.landing < 0.04
        and s["life"] >= 18
        and s["food"] >= 17
        and s["air"] >= 300
        and s["damage_recent"] < 0.5
        and s["wooden_pickaxe"] > 0
        and not (s["coal"] or s["torch"])
    )


class BankReturn:
    """The only movement allowed is back along the just walked staircase."""

    def __init__(self, entry, s, yaw):
        self.entry = entry
        self.start = s
        self.yaw = yaw
        self.hops = 0
        self.hop = -99
        self.rest = None
        self.still = 0

    def _position(self, x, z):
        a = math.radians(self.yaw)
        x, z = x - self.entry["x"], z - self.entry["z"]
        return x * math.sin(a) - z * math.cos(a), x * math.cos(a) + z * math.sin(a)

    @classmethod
    def plan(cls, entry, s, pov, land, path):
        if (
            not entry
            or not _dry(s, land)
            or s["life"] < entry["life"]
            or entry["y"] < 63.98
            or not 0 <= entry["y"] - s["y"] <= 2.05
            or not 24 <= s["ticks"] - entry["ticks"] <= 480
            or s["cobblestone"] != entry["cobblestone"]
            or s["dirt"] <= entry["dirt"]
            or not -5 <= s["pitch"] <= 50
            or not _distant_water(pov)
        ):
            return None
        outward = 90 * round(s["yaw"] / 90)
        move = cls(entry, s, outward + 180)
        length, _ = move._position(s["x"], s["z"])
        if not 1.12 <= length <= 4 or abs(angle(s["yaw"] - outward)) > 5:
            return None
        last = peak = 0
        for x, y, z in path:
            along, across = move._position(x, z)
            # Colliding with the first grass step can roll back a predicted
            # position by a fraction of a tile. Reject any actual reversal.
            peak = max(peak, along)
            if (
                abs(across) > 0.48
                or along < -0.04
                or peak - along > 0.32
                or not -0.30 <= along - last <= 0.45
                or not -2.1 <= y - entry["y"] <= 0.04
            ):
                return None
            last = along
        return move if abs(last - length) <= 0.30 else None

    def step(self, s, pov, land, level):
        t = s["ticks"]
        age = t - self.start["ticks"]
        along, across = self._position(s["x"], s["z"])
        length = self._position(self.start["x"], self.start["z"])[0]
        if (
            not _dry(s, land)
            or s["life"] < self.start["life"]
            or age > 116
            or abs(across) > 0.50
            or not -0.35 <= along <= length + 0.56
            or not -2.12 <= s["y"] - self.entry["y"] <= 1.35
        ):
            return "abort", {}
        dyaw = angle(self.yaw - s["yaw"])
        camera = np.clip([10 - s["pitch"], dyaw], -7, 7).astype(np.float32)
        if abs(dyaw) > 1 or abs(s["pitch"] - 10) > 1 or age < 8:
            return "turn", {"camera": camera, "sneak": 1}
        if level != "clear" or land.edge or land.open_side or _warning(pov):
            return "abort", {}
        if along <= 0.76 and length - along >= 1.0:
            # Residual momentum and a jump apex are not proof of support.
            here = (s["x"], s["y"], s["z"])
            if not self.rest or math.dist(here, self.rest) > 0.035:
                self.rest, self.still = here, 0
            if (
                abs(round(s["y"]) - s["y"]) <= 0.015
                and self.entry["y"] - 1.02 <= s["y"] <= self.entry["y"] + 0.02
            ):
                self.still += 1
            else:
                self.still = 0
            if self.still >= 8:
                return "ready", {"sneak": 1}
            return "settle", {"sneak": 1}
        cmd = {"forward": 1}
        if t - self.hop >= 14 and abs(s["y"] - round(s["y"])) < 0.02:
            if self.hops >= 2:
                return "abort", {}
            self.hops += 1
            self.hop = t
            cmd["jump"] = 1
        return "return", cmd
