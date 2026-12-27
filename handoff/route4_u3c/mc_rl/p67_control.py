"""U3-C: bounded, interruptible recovery around the ordinary U3 skill calls.

The day clock, inventory checks, recipe execution, water recovery and retreat
deadlines stay in Day. Only public observations are used. All retries spend
the original budget and use fresh observations before resuming a skill.
"""

from collections import deque
from dataclasses import dataclass
import math

from mc_rl.p6_bore import _warning
from mc_rl.p67_craft import packed_kitchen
from mc_rl.p67_day import Day
from mc_rl.p67_precision import bad_landing
from mc_rl.woodland_v4 import angle, bearing


def _turn(s, yaw, pitch=8):
    return {
        "sneak": 1,
        "camera": [
            max(-8, min(8, pitch - s["pitch"])),
            max(-10, min(10, angle(yaw - s["yaw"]))),
        ],
    }


def _grounded(s):
    return abs(round(s["y"]) - s["y"]) < 0.02


def _xz(s):
    return s["x"], s["z"]


@dataclass
class BoreRetry:
    reason: str
    start: dict
    heading: float
    stable: int = 0
    moved: bool = False
    anchor: tuple = None

    def step(self, s, pov, terrain, level):
        """A short check at the landing, or one dry surface change of cell."""
        age = s["ticks"] - self.start["ticks"]
        flat = abs(s["y"] - self.start["y"]) < 0.025
        offset = math.dist(_xz(s), _xz(self.start))
        if age > 56 or not flat or not _grounded(s) or offset > 1.56:
            return "unstable", None
        if self.reason == "drop" and offset > 0.18:
            return "drift", None
        turn = abs(angle(self.heading - s["yaw"]))
        if turn > 5 or abs(s["pitch"] - 8) > 5:
            # No translation while bringing the ground into view.
            if terrain.hot or terrain.mode != "land" or age >= 22:
                return "unsafe", None
            return "turn", _turn(s, self.heading)
        if bad_landing(terrain, level) or _warning(pov):
            return "unsafe", None
        if self.reason != "drop" and not self.moved:
            different = any(
                math.floor(s[k]) != math.floor(self.start[k]) for k in ("x", "z")
            )
            if offset >= 0.68 and different:
                self.moved = True
            elif age < 40 and offset < 1.22:
                return "shift", {"sneak": 1, "forward": 1}
            else:
                return "no_new_site", None
        if self.anchor is None or math.dist(self.anchor, _xz(s)) > 0.035:
            self.anchor = _xz(s)
            self.stable = 0
        self.stable += 1
        if self.stable >= 8:
            return "ready", {"sneak": 1}
        return "settle", {"sneak": 1}


class ControlDay(Day):
    SEARCH_TICKS = 1280
    AFTER_ENTRY = 160
    IDLE = ("scan", "survey", "search", "viewpoint", "explore", "relock", "recall")

    def reset(self):
        super().reset()
        self.empty_coal = self.after_entry = 0
        self.last_ore = -10000
        self.first_entry = None
        self.retry = None
        self.retried = False
        self.air_positions = deque(maxlen=14)
        self.damage_tick = self.wet_tick = -10000
        self.rest_since = self.probe_until = None
        self.probe_used = False
        self.shore_from = self.shore_walk = None
        self.last_dry = None
        self.diag = {}

    def _observe(self, obs):
        old = self.last_state
        prior = self.retreat_reason
        active = self.active
        before = self.stage
        # Queued macro ticks reuse the last trace. A one-tick event must not
        # be counted as another hit, search or planner call on the next tick.
        self.trace = {
            k: v
            for k, v in self.trace.items()
            if k not in self.diag and k not in ("planner", "exploration")
        }
        self.diag = {}
        s = super()._observe(obs)
        t = s["ticks"]
        wet = s["air"] < 300 or self.terrain.mode == "water" or self.swimming
        if wet:
            self.wet_tick = t
            if not self.swimming:
                self.shore_from = self.last_dry
            self.shore_walk = None
        elif self._safe_floor(s):
            self.last_dry = (t, *_xz(s))
        if old and old["life"] > s["life"]:
            single = t - self.damage_tick > 320
            self.damage_tick = t
            self.rest_since = None
            self.diag["damage"] = old["life"] - s["life"]
            if wet or t - self.wet_tick <= 96 or self.probe_until is not None:
                self.retreat_reason = self.retreat_reason or "exposed_hit"
            if (
                single
                and not self.probe_used
                and prior is None
                and self.retreat_reason == "damage"
                and t - self.wet_tick > 96
                and (active == "hunt" or before == "explore")
                and self.bore_entry is None
                and not s["sealed"]
                and s["life"] >= 14
                and s["food"] >= 16
                and self.budget.deadline - t >= 1800
                and self._fall_evidence(s)
            ):
                self.rest_since = t
                self.diag["fall_check"] = "isolated"
            self.probe_until = None
        self.air_positions.append((t, s["y"]))
        if self.rest_since is not None and (
            wet or self.terrain.hot or self.inside or self.retreat_reason != "damage"
        ):
            self.rest_since = None
            self.diag["fall_check"] = "interrupted"
        if self.probe_until is not None:
            if self.retreat_reason or wet:
                self.probe_until = None
            elif self.last_gain >= self.probe_until - 320 or (
                self._safe_floor(s) and math.dist(self.probe_origin, _xz(s)) >= 3
            ):
                self.probe_until = None
                self.diag["probe"] = "progress"
            elif t >= self.probe_until:
                self.retreat_reason = "probe_timeout"
                self.probe_until = None
                self._interrupt("probe_timeout")
        return s

    def _fall_evidence(self, s):
        t = s["ticks"]
        recent = [y for tick, y in self.air_positions if 0 < t - tick <= 12]
        return bool(
            recent
            and max(recent) - s["y"] >= 3.0
            and any(y > s["y"] + 0.25 for y in recent[-3:])
        )

    def _safe_floor(self, s):
        return (
            _grounded(s)
            and s["air"] >= 300
            and not bad_landing(self.terrain, self.level)
        )

    def _rest(self, s):
        t = s["ticks"]
        elapsed = t - self.rest_since
        if (
            elapsed >= 160
            or s["food"] < 16
            or s["sealed"]
            or self.budget.deadline - t < 1800
            or self.inside
            or (self.risk != "blind" and not self._safe_floor(s))
        ):
            self.diag["fall_check"] = "refused"
            self.rest_since = None
            return None
        if (
            elapsed >= 80
            and s["damage_recent"] < 0.5
            and s["life"] >= 20
            and self._safe_floor(s)
            and len(self.air_positions) >= 8
            and all(abs(y - s["y"]) < 0.02 for _, y in self.air_positions)
        ):
            self.retreat_reason = self.rest_since = None
            self.probe_used = True
            self.probe_until = t + 320
            self.probe_origin = _xz(s)
            self.next_scan = t
            self.diag["fall_check"] = "resume"
            return None
        self._stage("rescue", "check_landing")
        self.pending = "sneak"
        return _turn(s, s["yaw"])

    def _leave_water(self, s):
        action = super()._leave_water(s)
        if s["ticks"] - self.damage_tick <= 192 or self.retreat_reason:
            start = _xz(s)
            # Keep the heading that made the dry handoff unless it faces the
            # last entry path. Only a short safe forward walk is authorized.
            yaw = s["yaw"]
            if self.shore_from:
                _, x, z = self.shore_from
                if math.hypot(x - start[0], z - start[1]) > 1:
                    direction = bearing(start[0] - x, start[1] - z)
                    if abs(angle(yaw - direction)) > 105:
                        yaw = direction
            self.shore_walk = (s["ticks"], start, yaw)
        return action

    def _clear_shore(self, s):
        tick, start, yaw = self.shore_walk
        age = s["ticks"] - tick
        if age > 32 or math.dist(start, _xz(s)) >= 2.5 or self.terrain.hot:
            self.shore_walk = None
            return None
        if age <= 16 and (abs(s["pitch"] - 8) > 6 or abs(angle(yaw - s["yaw"])) > 6):
            self._stage("rescue", "shore_look")
            self.pending = "sneak"
            return _turn(s, yaw)
        if (
            not self._safe_floor(s)
            or abs(angle(yaw - s["yaw"])) > 6
            or abs(s["pitch"] - 8) > 6
            or (age > 20 and math.dist(start, _xz(s)) < 0.2)
        ):
            self.shore_walk = None
            return None
        self._stage("rescue", "leave_bank")
        self.pending = "forward"
        return {"forward": 1}

    def _surface_available(self, s):
        if self.active == "coal":
            return True  # in-flight work is ended by _surface_exhausted
        if self.bore_entry is not None:
            return (
                self.after_entry < self.AFTER_ENTRY
                and self.empty_coal < self.SEARCH_TICKS
                and self.budget.band != "hazard"
                and self.budget.deadline - s["ticks"] >= 1200
            )
        return self.empty_coal < self.SEARCH_TICKS

    def _surface_exhausted(self, s):
        if self.phase not in self.IDLE or s["ticks"] - self.last_ore <= 12:
            return False
        return bool(
            self.empty_coal >= self.SEARCH_TICKS
            or (self.bore_entry is not None and self.after_entry >= self.AFTER_ENTRY)
            or super()._surface_exhausted(s)
        )

    def _begin(self, name, s, limit=None):
        super()._begin(name, s, limit)
        if name == "bore":
            self.first_entry = s
        if name == "coal":
            self.diag["search_start"] = self.empty_coal

    def _stop(self, reason):
        if self.active == "bore":
            self.retry = None
        super()._stop(reason)
        if self.empty_coal >= self.SEARCH_TICKS or self.after_entry >= self.AFTER_ENTRY:
            self.surface_remaining = None

    def _charge_surface(self, s):
        # Count reorientation as part of this search too. A restart or
        # detour never resets the cumulative, per-episode counters.
        if self.stage == "coal":
            if (
                self.trace.get("decision")
                and self.trace.get("source") == "ore"
                and self.trace.get("box")
            ):
                self.last_ore = s["ticks"]
            if self.phase in self.IDLE and s["ticks"] - self.last_ore > 12:
                self.empty_coal += 1
            if self.bore_entry is not None:
                self.after_entry += 1

    def _enough_to_retry(self, s):
        return (
            not self.retreat_reason
            and s["air"] >= 300
            and s["wooden_pickaxe"]
            and s["hand"] == "wooden_pickaxe"
            and s["life"] >= 18
            and s["damage_recent"] < 0.5
            and s["food"] >= 16
            and not (s["coal"] or s["torch"])
            and not self.terrain.hot
            and self.terrain.mode == "land"
            and self.budget.deadline - s["ticks"] >= 1500
            and self.request_limit - (s["ticks"] - self.start_tick) >= 500
        )

    def _retry_stop(self, s, child, reason):
        if (
            self.bank_used
            or self.retried
            or not self._enough_to_retry(s)
            or not _grounded(s)
            or self.stone_only
            or self.bore_entry is None
        ):
            return False
        entry = self.bore_entry
        height = entry["y"] - s["y"]
        if s["life"] < entry["life"]:
            return False
        if reason == "drop":
            previous = getattr(child, "last_y", None)
            if (
                previous is None
                or not 1.35 < previous - s["y"] <= 2.25
                or not 1.35 < height <= 2.25
                or self._unsafe_dig()
                or self.terrain.edge
                or self.terrain.open_side
            ):
                return False
            yaw = s["yaw"]
        elif reason in ("wet", "narrow", "canopy"):
            if (
                abs(height) > 0.1
                or s["ticks"] - self.start_tick >= 240
                or s["cobblestone"] > entry["cobblestone"]
                or (s["sky"] < 0.5 and s.get("sky_light", 0) < 10)
            ):
                return False
            # A coastal warning is ahead. Face inland before selecting any
            # movement. A lateral shift here can simply follow the bank.
            turn = (
                180
                if reason == "wet"
                else (90 if self.terrain.clearer == "right" else -90)
            )
            yaw = s["yaw"] + turn
        else:
            return False
        # This is the same single retry as BankReturn. Keep original start_tick.
        self.retried = self.bank_used = True
        self.retry = BoreRetry(reason, s, angle(yaw))
        return True

    def _retry_goal(self, s):
        if (
            self.retry.reason == "drop"
            and s["raw_meat"]
            and s["cobblestone"] < 8
            and not (s["cooked"] or self.cooked or s["furnace"] or s["furnace_near"])
            and packed_kitchen(s, torch=False)
        ):
            return "stone"
        return "bore"

    def _resume_bore(self, obs, s):
        r = self.retry
        if self._enough_to_retry(s):
            phase, cmd = r.step(s, obs["pov"], self.terrain, self.level)
        else:
            phase, cmd = "reserve", None
        self._stage("bore", "retry_" + phase)
        self.trace.update(retry_reason=r.reason, retry_stable=r.stable)
        self.pending = "sneak"
        if cmd is None:
            self._stop("retry_" + phase)
            return {"sneak": 1}
        if phase == "ready":
            child = self._child("bore")
            self.stone_only = self._retry_goal(s) == "stone"
            child.reset()
            child.inland = True
            if r.reason == "drop":
                # Depth stays relative to the first entrance. The next tick
                # checks RGB hazards again before reconstructing the staircase.
                child.origin = self.bore_entry.copy()
                child.yaw = 90.0 * round(s["yaw"] / 90.0)
            child.limit = self.request_limit - (s["ticks"] + 1 - self.start_tick)
            self.bore_progress.clear()
            self.tunnel_trail.clear()
            self.trace.update(remaining=child.limit, stone_only=self.stone_only)
            self.retry = None
        return cmd

    def _next(self, obs, env, s):
        if (
            self.swimming
            or self.tunnel_exit is not None
            or s["air"] < 300
            or self.terrain.mode == "water"
            or self.terrain.hot
        ):
            return super()._next(obs, env, s)
        if self.shore_walk:
            cmd = self._clear_shore(s)
            if cmd is not None:
                return cmd
        if self.rest_since is not None:
            cmd = self._rest(s)
            if cmd is not None:
                return cmd
        if self.retry and self.active == "bore":
            return self._resume_bore(obs, s)
        # Do not abandon an active harvest just because it is near a bank.
        if (
            self.budget.band == "hazard"
            and self.budget.deadline - s["ticks"] <= 1200
            and not self.retreat_reason
            and self.phase in self.IDLE
            and self.active in ("coal", "hunt")
            and self.empty_coal >= 360
            and s["ticks"] - self.last_ore > 12
            and not self.trace.get("box")
        ):
            self.retreat_reason = "shore_reserve"
            self._interrupt(self.retreat_reason)
        return super()._next(obs, env, s)

    def __call__(self, obs, env):
        cmd = super().__call__(obs, env)
        self._charge_surface(self.last_state)
        self.trace.update(self.diag)
        self.trace.update(
            empty_coal=self.empty_coal,
            after_entry=self.after_entry,
            recent_hit=self.damage_tick,
            retry_used=self.bank_used,
            terrain_mode=self.terrain.mode,
            probe_until=self.probe_until,
        )
        if self.first_entry:
            self.trace["entry_height"] = self.first_entry["y"]
        return cmd
