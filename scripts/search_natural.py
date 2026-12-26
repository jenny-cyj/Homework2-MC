"""Replay the natural development point in the B handoff, with locked pose."""

import argparse
import os
from pathlib import Path
from typing import ClassVar

import cv2
import torch

from mc_rl.display import ensure_display
from mc_rl.unified import build_unified
from scripts.search_trial import run
from scripts.start_malmo_client import delay_connection
from survive_day.survive_specs import SurviveDayEnvSpec, handlers, require_java8
from survive_day.wrappers import SurviveDayWrapper


class Natural(SurviveDayEnvSpec):
    spec: ClassVar[dict] = {"seed": 76190521, "start": [-68.5, 76, 250.5, 180, 0]}

    def create_agent_start(self):
        return [handlers.AgentStartPlacement(*self.spec["start"])]

    def create_server_initial_conditions(self):
        return [
            handlers.TimeInitialCondition(allow_passage_of_time=False, start_time=3000),
            handlers.WeatherInitialCondition("clear"),
            handlers.SpawningInitialCondition(False),
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=("u2", "memory"))
    p.add_argument("--ticks", type=int, default=240, choices=(240, 360))
    p.add_argument("--group", default="natural")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    agent = build_unified(
        dynamic=True,
        device=os.environ.get(
            "MC_YOLO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        ),
        search_memory=a.arm != "u2",
    )
    world = SurviveDayWrapper(
        Natural(Natural.spec["seed"], resolution=(512, 512)).make(),
        action_repeat=1,
        strip_reward=True,
    )
    try:
        print(
            run(
                world,
                agent,
                a.root,
                group=a.group,
                lane="hill",
                variant=0,
                arm=a.arm,
                limit=a.ticks,
                natural=Natural.spec,
            )
        )
    finally:
        world.close()
