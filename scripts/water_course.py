"""Water escape drills. Geometry is private to the world builder and scorer."""

import argparse
import os
import json
import time
import traceback
from pathlib import Path

import torch

from mc_rl.navigation_agent import build
from scripts.navigation_course import (
    SEED,
    SurviveDayWrapper,
    cuboid,
    ensure_display,
    handlers,
    require_java8,
)
from scripts.start_malmo_client import delay_connection
from scripts.unified_course import Course

LANES = ("shallow", "deep", "cliff", "slot", "forest", "wide", "roof", "bend")


def layout(lane, v):
    import random

    if lane not in LANES:
        raise ValueError(lane)
    rng = random.Random(9471 + v * 47 + LANES.index(lane))
    a, b, c, d = [rng.randint(7, 12) for _ in range(4)]
    d = rng.randint(3, 6)
    depth = rng.randint(4, 8)
    if lane == "shallow":
        depth = 1
    if lane == "wide":
        a, b, c, d = [rng.randint(13, 19) for _ in range(4)]
    if lane == "roof":
        depth = 7
    if lane in ("slot", "bend"):
        d = rng.randint(7, 10)
    blocks = []

    def put(x, y, z, X, Y, Z, t):
        for i in range(v % 4):
            x, z, X, Z = -Z, x, -z, X
        blocks.append([x, y, z, X, Y, Z, t])

    put(-a, 64 - depth, -b, c, 63, d, "water")
    if lane in ("slot", "bend", "cliff"):
        gap = rng.choice([-1, 1]) * rng.randint(2, 4)
        put(
            -a - 1, 64, d + 1, gap - 3 if lane != "cliff" else c + 1, 66, d + 2, "stone"
        )
        if lane != "cliff":
            put(gap + 3, 64, d + 1, c + 1, 66, d + 2, "stone")
            put(-a - 1, 64, -b - 1, c + 1, 66, -b - 1, "stone")
            put(-a - 1, 64, -b, -a - 1, 66, d, "stone")
            put(c + 1, 64, -b, c + 1, 66, d, "stone")
        if lane == "bend":
            put(min(gap, 0) - 1, 64 - depth, d - 4, max(gap, 0) + 1, 66, d - 3, "stone")
    if lane == "roof":
        put(-3, 62, -4, 3, 64, 2, "stone")
    if lane == "forest":
        put(-a - 1, 61, d + 1, c + 1, 63, d + 4, "sand")
        for x in range(-a, c + 1, 3):
            z = rng.randint(d + 1, d + 2)
            put(x, 64, z, x, 68, z, "log")
            put(x - 2, 68, z - 2, x + 2, 70, z + 2, "leaves")
    yaw = rng.randint(-179, 179)
    return {"start": [0.5, 64 - depth, 0.5, yaw, 0], "blocks": blocks}


class WaterCourse(Course):
    lane = "wood"
    spec = layout("deep", 0)

    def create_server_world_generators(self):
        return [handlers.FlatWorldGenerator(generatorString="1;7,62x3,2;1")]

    def create_agent_start(self):
        return [handlers.AgentStartPlacement(*self.spec["start"])]

    def create_server_decorators(self):
        xml = "".join(cuboid(*b) for b in self.spec["blocks"])
        return [handlers.DrawingDecorator(xml)]


def worker(root, idx):
    torch.set_num_threads(1)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    agent = build(
        "U2",
        device=os.environ.get(
            "MC_YOLO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        ),
    )
    world = SurviveDayWrapper(
        WaterCourse(SEED, resolution=(512, 512)).make(),
        action_repeat=1,
        strip_reward=True,
    )
    try:
        last = time.monotonic()
        while time.monotonic() - last < 1800 and not (root / "stop").exists():
            job = next(iter(sorted((root / "queue").glob("*.json"))), None)
            if job is None:
                time.sleep(1)
                continue
            work = root / f"worker{idx}.job"
            try:
                job.rename(work)
            except FileNotFoundError:
                continue
            params = json.loads(work.read_text())
            print("START", params, flush=True)
            try:
                import importlib

                import scripts.water_trial as trial

                importlib.reload(trial)
                spec = world.task.spec = layout(params["lane"], params["variant"])
                result = trial.run(world, agent, root, spec, **params)
                print("FINISH", result, flush=True)
                work.unlink()
            except Exception:
                traceback.print_exc()
                work.rename(root / "log" / (job.stem + ".failed"))
                raise
            last = time.monotonic()
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("client", type=int)
    args = p.parse_args()
    worker(args.root, args.client)
