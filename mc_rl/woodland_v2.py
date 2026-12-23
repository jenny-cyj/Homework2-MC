"""Route 4 movement experiment. Keep the original survival policy intact."""
from collections import deque
import math

import numpy as np

from mc_rl.woodland import Woodland


def exposed_drop(pov):
    """Heuristic for a high ledge at level pitch, using only public RGB.

    Distant terrain has finer textures than nearby blocks. Look for a dense
    patch below an open horizon, not just sky (also common on flat ground).
    """
    h, w = pov.shape[:2]
    horizon = pov[h//3:4*h//7, w//4:3*w//4].astype(np.float32)
    sky = (horizon[:, :, 2] > horizon[:, :, 0] + 18).mean()
    ground = pov[3*h//5:17*h//20, w//3:2*w//3].astype(np.float32)
    edges = [np.abs(np.diff(ground, axis=i)).mean(axis=2) > 3 for i in (0, 1)]
    density = sum(e.mean() for e in edges) / 2
    return density > 0.59 or (sky > 0.35 and density > 0.45)


class WoodlandV2(Woodland):
    """Explore by walking away from spawn, remembering blocked approaches."""

    def reset(self):
        super().reset()
        self.last_xz = None
        self.slow_steps = 0
        self.blocks = deque(maxlen=16)
        self.detour = 0
        self.second_turn = None
        self.best_distance = 0.0
        self.no_progress = 0

    def decide(self, pov, s):
        if self.task != "explore":
            return super().decide(pov, s)
        return self.explore(pov, s)

    def explore(self, pov, s):
        # Only count a collision after trying to move, never while turning.
        x, z = s["x"], s["z"]
        if self.last_xz is not None and self.previous == "forward_jump":
            moved = math.hypot(x - self.last_xz[0], z - self.last_xz[1])
            self.slow_steps = self.slow_steps + 1 if moved < 0.30 else 0
        else:
            self.slow_steps = 0
        self.last_xz = x, z
        if s["dist"] > self.best_distance + 0.5:
            self.best_distance = s["dist"]
            self.no_progress = 0
        else:
            self.no_progress += 1

        # Jump also keeps us on the surface. Change heading if trapped at a bank.
        if s["air"] < 292 and self.slow_steps < 3:
            self.phase = "swim"
            return "forward_jump"

        high_edge = (not getattr(self, "external_navigation", False) and
                     s["air"] >= 292 and s["y"] >= 76 and abs(s["pitch"]) < 10
                     and exposed_drop(pov))
        # Two short detours can cancel each other in a corner. Count time
        # since a distance record, including turns. Take a wider exit after
        # sustained stagnation, even if the player is still moving locally.
        if self.second_turn:
            turn, self.second_turn = self.second_turn, None
            self.phase = "escape"
            return turn
        if self.no_progress >= 20:
            self.phase = "escape"
            self.no_progress = 0
            self.detour = 7
            self.blocks.append((x, z, s["yaw"]))
            self.second_turn = self.turn_away(s, 120)
            return self.second_turn

        if high_edge or self.slow_steps >= 2:
            self.blocks.append((x, z, s["yaw"]))
            self.detour = 3
            self.phase = "ledge" if high_edge else "detour"
            return self.turn_away(s, 60)

        # Let a detour clear the obstacle before steering outwards again.
        if self.detour:
            self.detour -= 1
        elif s["dist"] > 4 and abs(s["home_rel"]) < 110:
            self.phase = "steer"
            return "turn_left_big" if s["home_rel"] > 0 else "turn_right_big"

        self.phase = "explore"
        return "forward_jump"

    def turn_away(self, s, angle):
        if self.direction_score(s, angle) >= self.direction_score(s, -angle):
            return "turn_right_big"
        return "turn_left_big"

    def direction_score(self, s, turn):
        # Prefer increasing radial distance; avoid recently blocked headings nearby.
        yaw = s["yaw"] + turn
        score = -math.cos(math.radians(s["home_rel"] - turn)) if s["dist"] > 2 else 0
        for x, z, blocked_yaw in self.blocks:
            if math.hypot(x - s["x"], z - s["z"]) < 4:
                score -= 3 * max(0, math.cos(math.radians(yaw - blocked_yaw)))
        return score
