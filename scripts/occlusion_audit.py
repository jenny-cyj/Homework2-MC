"""Replay one or more independent RGB clips with pose and action logs.

python -m scripts.occlusion_audit OUT.jsonl CLIP [CLIP ...] [--weights trunk.torchscript]
Each CLIP has trace.json with a rows list and <tick>.png samples. 'attack'
in keys is the action AFTER that observation. Continuous attack probes can
set dig=true in trace.json. No ground truth or seed enters the detector.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from mc_rl.occlusion_review import oak_proposals, review_coal


def trunk_boxes(model, im):
    return [[512*(x-w/2), 512*(y-h/2), 512*(x+w/2), 512*(y+h/2), score]
            for x, y, w, h, score in model.candidates(im, .10)]


def replay(folder, model=None):
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8-sig"))
    anchor = before = prev = None
    previous_tick = -1
    was_attacking = False
    for row in trace["rows"]:
        t = row["t"]
        if t <= previous_tick:
            raise ValueError("Ticks must increase within a clip")
        previous_tick = t
        pose = tuple(row[k] for k in ("x", "y", "z", "yaw", "pitch"))
        attack = trace.get("dig", False) or "attack" in row.get("keys", ())
        if not prev or prev[:3] != pose[:3]:
            anchor = None
        if prev != pose or not was_attacking:
            before = None
        prev = pose
        frame = folder / f"{t}.png"
        if not frame.exists():
            if not attack:
                before = None
            was_attacking = attack
            continue
        with Image.open(frame) as pic:
            im = np.array(pic.convert("RGB"))
        start = time.perf_counter()
        result = review_coal(im, t, row["yaw"], row["pitch"], anchor=anchor,
                             stationary=anchor is not None, attacking=was_attacking,
                             before=before)
        coal_ms = (time.perf_counter()-start)*1000
        if result.anchor is not None:
            anchor = result.anchor
        if attack and not was_attacking:
            before = im
        if attack or was_attacking:
            anchor = None
        was_attacking = attack
        start = time.perf_counter()
        oak = oak_proposals(im)
        oak_ms = (time.perf_counter()-start)*1000
        yield dict(clip=folder.name, tick=t, attacking=attack,
                   source=result.source, boxes=result.detections, degrees=result.error_deg,
                   bark=oak, trunk=trunk_boxes(model, im) if model else None,
                   coal_ms=round(coal_ms, 2), oak_ms=round(oak_ms, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = None
    if args.weights:
        import torch
        from mc_rl.day_vision import DayVision
        torch.set_num_threads(1)
        model = DayVision(args.weights, device="cpu")
    with args.out.open("x", encoding="utf-8") as log:
        for d in args.clips:
            for row in replay(d, model):
                print(json.dumps(row), file=log)
            log.flush()
            print(d.name, flush=True)


if __name__ == "__main__":
    main()
