"""Fixed-resource drills. Geometry is private to the world builder and scorer."""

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


def layout(lane, v):
    # Each split changes range, side, initial sub-block alignment and obstacle position.
    sign = 1 if v % 2 == 0 else -1
    z = [9, 10, 11, 10, 12, 11, 10, 12, 11, 13, 12, 10][v % 12]
    x = sign * [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1][v % 12]
    start = [
        0.5
        + sign
        * [0, 0.1, -0.15, 0.2, 0.1, -0.25, 0.25, -0.1, -0.2, 0.15, -0.25, 0.05][v % 12],
        64,
        0.5 - (v % 3) * 0.2,
        sign * [0, -3, 3, 2, -4, 4, -2, 2, 0, 3, -1, 1][v % 12],
        0,
    ]
    b = 4 + (v // 2) % 2
    blocks = []
    height = 0
    if lane in ("step", "stairs", "mix"):
        levels = (
            [b]
            if lane == "step"
            else ([3 + (v % 2), 7 + (v % 2)] if lane == "stairs" else [z - 3])
        )
        for i, front in enumerate(levels):
            blocks.append([-12, 64 + i, front, 12, 64 + i, z + 8, "grass"])
        height = len(levels)
    if lane in ("wall", "mix", "gate", "slalom"):
        a = -sign
        blocks.append([min(a, 0), 64, b, max(a, 0), 65, b, "stone"])
        if lane == "gate":
            blocks.append([3 * sign, 64, b, 3 * sign, 66, b + 1, "stone"])
        if lane == "slalom":
            blocks.append(
                [
                    min(sign, 2 * sign),
                    64,
                    z - 3,
                    max(sign, 2 * sign),
                    65,
                    z - 3,
                    "stone",
                ]
            )
    return {"start": start, "target": [x, 64 + height, z], "blocks": blocks}


class StaticCourse(Course):
    lane = "wood"
    spec = layout("flat", 0)

    def create_server_world_generators(self):
        return [handlers.FlatWorldGenerator(generatorString="1;7,62x3,2;1")]

    def create_agent_start(self):
        return [
            handlers.AgentStartPlacement(*self.spec["start"])
        ] + super().create_agent_start()[1:]

    def create_server_decorators(self):
        x, y, z = self.spec["target"]
        xml = "".join(cuboid(*b) for b in self.spec["blocks"])
        if self.lane == "wood":
            xml += cuboid(x, y, z, x, y + 6, z, "log")
        else:
            xml += cuboid(x - 1, y, z, x + 1, y + 3, z + 1, "coal_ore")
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
        StaticCourse(SEED, resolution=(512, 512)).make(),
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
                import scripts.static_trial as trial

                world.task.lane = params["item"]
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
