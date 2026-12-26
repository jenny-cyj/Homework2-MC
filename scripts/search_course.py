"""Paired U2 search trials. Only the evaluator knows world geometry."""

import argparse
import os
import importlib
import json
import time
import traceback
from pathlib import Path

import cv2
import torch

from mc_rl.unified import build_unified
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

LANES = ("near", "crown", "slope", "rear", "grove", "bank", "ore", "cow", "empty")


def layout(lane, v):
    if lane == "hill":
        from scripts.search_natural import Natural

        return Natural.spec
    if lane not in LANES:
        raise ValueError(lane)
    sign = 1 if v % 2 == 0 else -1
    x, y, z = sign * (2 + v % 3), 64, 10 + v % 4
    yaw = [0, -7, 5, -4, 8, -3][v % 6]
    blocks = []
    if lane == "near":
        x, z = 0, 3 + v % 3
    elif lane == "slope":
        blocks.append([-10, 64, 3 + v % 2, 10, 64, 19, "grass"])
        blocks.append([-10, 65, 7 + v % 2, 10, 65, 19, "grass"])
        y += 2
    elif lane == "rear":
        x, z = sign * (1 + v % 3), -6 - v % 3
    elif lane == "bank":
        blocks.append([-3, 61, 3, 3, 63, 6 + v % 2, "water"])
        x = sign * (6 + v % 2)
    elif lane == "ore":
        x, z = sign, 4 + v % 2
        yaw += sign * (63 + 27 * (v % 3))
        blocks.extend(
            [
                [-4, 64, z, 4, 68, z + 2, "stone"],
                [x - 1, 65, z, x + 1, 66, z, "coal_ore"],
            ]
        )
    elif lane == "cow":
        x, z = sign * 2, 5 + v % 3
        yaw += sign * 90
    if lane not in ("ore", "cow", "empty"):
        for a, b in (
            [(x, z), (-sign * 5, 6 + v % 3), (sign * 7, 8)]
            if lane == "grove"
            else [(x, z)]
        ):
            blocks.append([a, y, b, a, y + 5, b, "log"])
            if lane != "near":
                blocks.append([a - 2, y + 4, b - 2, a + 2, y + 6, b + 2, "leaves"])
                blocks.append([a, y + 4, b, a, y + 5, b, "log"])
            if lane in ("crown", "grove"):
                blocks.append([a - 1, y + 2, b - 2, a + 1, y + 3, b - 1, "leaves"])
    return {"start": [0.5, 64, 0.5, yaw, 0], "blocks": blocks, "target": [x, y, z]}


class SearchCourse(Course):
    lane = "near"
    spec = layout(lane, 0)

    def create_server_initial_conditions(self):
        if self.lane == "hill":
            from scripts.search_natural import Natural

            return Natural.create_server_initial_conditions(self)
        return super().create_server_initial_conditions()

    def create_server_world_generators(self):
        if self.lane == "hill":
            from survive_day.survive_specs import SeededWorldGenerator

            return [SeededWorldGenerator(self.spec["seed"], force_reset=True)]
        return [handlers.FlatWorldGenerator(generatorString="1;7,62x3,2;1")]

    def create_agent_start(self):
        items = [handlers.AgentStartPlacement(*self.spec["start"])]
        if self.lane in ("ore", "cow", "empty"):
            items.append(
                handlers.SimpleInventoryAgentStart(
                    [
                        {"type": "wooden_pickaxe", "quantity": 1},
                        {"type": "wooden_sword", "quantity": 1},
                    ]
                )
            )
        return items

    def create_server_decorators(self):
        if self.lane in ("empty", "hill"):
            return []
        xml = "".join(cuboid(*block) for block in self.spec["blocks"])
        if self.lane == "cow":
            x, y, z = self.spec["target"]
            xml += (
                f'<DrawEntity x="{x + 0.5}" y="{y}" z="{z + 0.5}" type="Cow" yaw="90"/>'
            )
        return [handlers.DrawingDecorator(xml)]


def worker(root, idx):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    env = SurviveDayWrapper(
        SearchCourse(SEED, resolution=(512, 512)).make(),
        action_repeat=1,
        strip_reward=True,
    )
    try:
        last = time.monotonic()
        while time.monotonic() - last < 1800 and not (root / "stop").exists():
            jobs = sorted((root / f"queue{idx}").glob("*.json"))
            job = next(iter(jobs or sorted((root / "queue").glob("*.json"))), None)
            if job is None:
                time.sleep(1)
                continue
            active = root / f"worker{idx}.job"
            try:
                job.rename(active)
            except FileNotFoundError:
                continue
            config = json.loads(active.read_text())
            print("START", config, flush=True)
            try:
                from scripts import search_trial

                if config["arm"] != "u2":
                    from mc_rl import search_memory

                    importlib.reload(search_memory)
                agent = build_unified(
                    dynamic=True,
                    device=os.environ.get(
                        "MC_YOLO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
                    ),
                    search_memory=config["arm"] != "u2",
                )
                env.task.lane = config["lane"]
                env.task.spec = layout(config["lane"], config["variant"])
                print(
                    "FINISH", search_trial.run(env, agent, root, **config), flush=True
                )
                active.unlink()
            except Exception:
                traceback.print_exc()
                active.rename(root / "log" / (job.stem + ".failed"))
            last = time.monotonic()
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("client", type=int)
    args = p.parse_args()
    worker(args.root, args.client)
