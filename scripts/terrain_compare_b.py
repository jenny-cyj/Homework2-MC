"""Compare plain U2 and both C configurations. Run in a fresh output directory."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from mc_rl.navigation_agent import build
from mc_rl.terrain_c import WEIGHTS, VARIANTS, attach, manifest, verify
from scripts.terrain_baseline import measure
from scripts.navigation_course import SEED, SurviveDayWrapper, ensure_display, require_java8
from scripts.start_malmo_client import delay_connection
from scripts.unified_course import Course, trial


def run_lane(env, arm, lane, root):
    folder = root / arm
    folder.mkdir(exist_ok=True)
    agent = build("U2", weights=WEIGHTS, device="cpu")
    if arm != "U2":
        attach(agent, arm, WEIGHTS)
        assert agent.depth_gate is not None
    sensor = agent.sensor
    evidence = []
    with (folder / (lane + "_terrain.jsonl")).open("x") as log:
        def record(pov, s, pose, previous, water_state, distance):
            terrain, row = measure(sensor, pov, s, pose, previous, water_state, distance)
            row["frame"] = f"{lane}_sensor_{int(pose.t)}.png"
            Image.fromarray(pov).save(folder / row["frame"])
            evidence.append(row)
            print(json.dumps(row, default=float), file=log, flush=True)
            return terrain
        agent.sensor = record
        start = time.monotonic()
        trial(env, agent, lane, folder, version="U2")
        elapsed = time.monotonic() - start
    data = json.loads((folder / (lane + ".json")).read_text())
    rows = data["decisions"]
    checks = [r["safety"].get("depth", {}) for r in rows]
    calls = [c for c in checks if c.get("status") == "call"]
    pose = [rows[0][k] for k in ("x", "y", "z", "yaw", "pitch", "life", "air",
                                   "hand", "wooden_pickaxe", "wooden_sword")]
    frame = np.array(Image.open(folder / (lane + "_0.png")), dtype=np.int16)
    texture = float(np.abs(np.diff(frame[310:470], axis=1)).mean())
    summary = dict(arm=arm, lane=lane, success=data["success"], ticks=data["ticks"],
                   hp=data["end"]["life"], air=data["end"]["air"], decisions=len(rows),
                   sensors=len(evidence), segmented=sum(int(x["terrain"]["segmented"]) for x in evidence),
                   depth_calls=len(calls), depth_ms=round(sum(c["ms"] for c in calls), 1),
                   sensor_ms=round(sum(x["sensor_ms"] for x in evidence), 1),
                   elapsed_s=round(elapsed, 2), start=pose, texture=round(texture, 3))
    return summary, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lanes", nargs="+", choices=("water","lava","wood","coal"), default=["water","lava"])
    parser.add_argument("--arms", nargs="+", choices=("U2", *VARIANTS), default=["U2", *VARIANTS])
    a = parser.parse_args()
    if len(set(a.lanes)) != len(a.lanes) or len(set(a.arms)) != len(a.arms):
        parser.error("Repeated lane or arm")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    files = manifest("S3_DA")
    verify(WEIGHTS, files)
    require_java8()
    ensure_display(force_new=True)
    delay_connection()
    a.out.mkdir(parents=True, exist_ok=False)
    cfg = dict(commits=["e077181", "f4983f5"], weights=files, arms=a.arms, lanes=a.lanes,
               device="cpu", seed=SEED, warmup=24, resolution=[512,512])
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    env = SurviveDayWrapper(Course(SEED,resolution=(512,512)).make(), action_repeat=1, strip_reward=True)
    issues = []
    try:
        with (a.out / "summary.csv").open("x", newline="") as f:
            writer = None
            for lane in a.lanes:
                reference = None
                for arm in a.arms:
                    print("START", lane, arm, flush=True)
                    row, frame = run_lane(env, arm, lane, a.out)
                    if reference is None:
                        reference = row["start"], frame
                    row["same_start"] = row["start"] == reference[0]
                    row["mae"] = round(float(np.abs(frame-reference[1]).mean()), 3)
                    row["review"] = (not row["same_start"] or row["texture"] < 0.4
                                     or row["mae"] > 5 or row["sensors"] != row["decisions"])
                    if row["review"]:
                        issues.append((lane, arm))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print("FINISH", row, flush=True)
    finally:
        env.close()
    if issues:
        print("Review initial frames and logs before comparison:", issues)


if __name__ == "__main__":
    main()
