"""Opt-in short approach and landing guards. Uses only public RGB and pose."""

from collections import deque
from math import hypot

from mc_rl.day_navigation import Step, WaterState
from mc_rl.features import snapshot
from mc_rl.graded_agent import grade
from mc_rl.p6_navigation import Collector
from mc_rl.p67_hunt import Hunt
from mc_rl.terrain_observation import observe
from mc_rl.woodland_v4 import angle


class FineCollector(Collector):
    def reset(self):
        super().reset()
        self.near_view = self.last_size = None
        self.precision = False

    def _stride_ticks(self, pose, previous):
        # A one-tick displacement of 0.16 is normal walking, not a stall.
        if previous is None:
            return 4
        return max(1, min(4, int(pose.t - previous.t)))

    def navigate(self, s, delta, dist, kind, seen, slow, step, speed):
        box = self.trace.get("box")
        direct = (
            seen and box and kind in ("ore", "oak", "yolo", "spruce", "vine", "grain")
        )
        self.precision = False
        if direct:
            size = box[2] if self.wood else self.trace.get("scale", 0)
            bearing = angle(s["yaw"] + delta)
            old = self.last_size
            growing = (
                old
                and 0 < self.t - old[0] <= 6
                and abs(angle(bearing - old[1])) < 12
                and size > old[2] * 1.32
            )
            self.last_size = (self.t, bearing, size)
            close = (
                dist <= 2.5
                or (not self.wood and size >= 4.3 and self.trace.get("flecks", 0) >= 5)
                or (growing and dist <= 3.2)
            )
            if close:
                self.near_view = (
                    self.t,
                    bearing,
                    self.trace.get("elevation", s["pitch"]),
                )
                self.precision = True
            else:
                self.near_view = None
        elif self.near_view and not seen and self.cut < 0:
            t, yaw, pitch = self.near_view
            age = self.t - t
            if 0 < age <= 12 and self.trace.get("level") in ("clear", "caution"):
                self.trace.update(precision="recheck", last_direct_age=age)
                return self.issue(
                    "relock", (), angle(yaw - s["yaw"]), pitch - s["pitch"], duration=2
                )
            self.near_view = None
            if 12 < age <= 16:
                self.memory.reject(s, yaw)
                self.heading = None
                self.hits = 0
                self.trace.update(precision="expired")
                return self.issue("release", (), 20, -s["pitch"])
        self.step_evidence = step and self.trace.get("level") == "clear"
        self.previous_jump = self.jumps
        try:
            return super().navigate(s, delta, dist, kind, seen, slow, step, speed)
        finally:
            self.precision = False

    def issue(self, phase, keys=(), yaw=0.0, pitch=0.0, duration=4):
        if self.precision and phase == "approach" and "forward" in keys:
            # Keep the policy's four-tick angular speed, not its full translation.
            delta = self.trace.get("delta", 0.0)
            brake = abs(delta) >= 14
            if brake or ("jump" in keys and not self.step_evidence):
                if "jump" in keys:
                    self.jumps = self.previous_jump
                keys = () if brake else [k for k in keys if k != "jump"]
            stride = 1 if not brake and self.trace.get("dist", 10) < 1.65 else 2
            yaw = delta if brake else yaw * stride / duration
            pitch *= stride / duration
            duration = stride
            self.trace.update(
                precision="brake" if brake else "short",
                fine_ticks=stride,
                fine_step=bool(self.step_evidence),
            )
        if phase in ("cut", "avoid", "reject", "swim"):
            self.near_view = None
        return super().issue(phase, keys, yaw, pitch, duration)


def bad_landing(terrain, level):
    return (
        level in ("block", "emergency")
        or terrain.mode != "land"
        or terrain.edge
        or terrain.open_side
        or terrain.open_below
        or terrain.path
        or terrain.hot
        or terrain.wide
        or terrain.landing > 0.10
    )


class GuardedHunt(Hunt):
    def reset(self):
        super().reset()
        self.lost_views = deque(maxlen=4)
        self.step_water = WaterState()

    def _issue(self, phase, keys=(), yaw=0.0, pitch=0.0, stride=2):
        if (
            "forward" in keys
            and "jump" in keys
            and phase not in ("swim", "avoid")
            and bad_landing(self.terrain, self.level)
        ):
            self.trace["jump_veto"] = "takeoff"
            phase, keys, pitch, stride = (
                "look_ground",
                ("sneak",),
                12 - self.previous.pitch,
                2,
            )
        return super()._issue(phase, keys, yaw, pitch, stride)

    def _missing(self, pov):
        p = self.previous
        if self.t - self.track.confirmed >= 24 and self.t - self.attack > 112:
            yaw = self.track.heading
            if yaw is not None:
                hits = sum(
                    self.t - tick <= 240
                    and hypot(p.x - x, p.z - z) < 3
                    and abs(angle(yaw - a)) <= 30
                    for tick, x, z, a in self.lost_views
                )
                self.lost_views.append((self.t, p.x, p.z, yaw))
                if hits >= 2:
                    self._release("lost_before_swing", ban=True)
                    self.lost_views.clear()
                    return self._issue("release", yaw=32, pitch=-p.pitch, stride=4)
        return super()._missing(pov)

    def __call__(self, obs, env):
        if (
            self.t < self.until
            and "forward" in self.keys
            and "jump" in self.keys
            and self.trace.get("phase") not in ("swim", "avoid")
        ):
            s = snapshot(obs)
            p = Step.here(dict(s, ticks=self.t))
            terrain = observe(
                obs["pov"],
                s,
                p,
                self.previous,
                self.step_water,
                1.8,
                rgb=True,
                lava_rgb=True,
            )
            level, _ = grade(terrain, p)
            if terrain.hot or terrain.mode == "water" or s["air"] < 300:
                self.until = self.t
            elif bad_landing(terrain, level):
                self.keys = ["sneak"]
                self.camera = [0.0, 0.0]
                self.until = self.t + 1
                self.trace.update(
                    jump_veto="stride", keys=self.keys, camera=self.camera
                )
        return super().__call__(obs, env)
