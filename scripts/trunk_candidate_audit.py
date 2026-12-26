"""Trace YOLO threshold, NMS and supplementary trunk evidence on RGB clips.

No policy ranking is presumed. nav.source/box, if supplied, are logged
verbatim alongside detector outputs. Coordinates are 512-pixel xyxy.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from mc_rl.day_vision import DayVision, decode
from mc_rl.trunk_review import trunk_cues, unsupported_canopy


def xyxy(box):
    x, y, w, h, score = box
    return [512*(x-w/2), 512*(y-h/2), 512*(x+w/2), 512*(y+h/2), score]


def audit(model, rgb, threshold=.10):
    image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
    start = perf_counter()
    with torch.inference_mode():
        raw = model._predict(image)
    boxes = [xyxy(b) for b in decode(raw, threshold)]
    mid = perf_counter()
    flags = [unsupported_canopy(rgb, b) for b in boxes]
    cues = [vars(c) for c in trunk_cues(rgb)]
    end = perf_counter()
    chosen = np.flatnonzero(raw[4] > threshold)
    return dict(n_raw=raw.shape[1], peak=float(raw[4].max()), threshold=threshold,
                pre_nms=raw[:, chosen].T.tolist(), nms_xyxy=boxes,
                flagged=flags, cues=cues, detector_ms=round((mid-start)*1000, 3),
                review_ms=round((end-mid)*1000, 3)), raw


def consecutive(ticks, hits, stride=4, count=3):
    """First sample, first confirmed tick, longest run. No gap interpolation."""
    if len(ticks) != len(hits) or stride <= 0 or count <= 0:
        raise ValueError("Invalid sequence")
    first = stable = prev = None
    run = longest = 0
    for t, hit in zip(ticks, hits):
        if prev is not None and t <= prev:
            raise ValueError("Ticks must increase")
        if not hit or prev is None or t-prev != stride:
            run = 0
        if hit:
            if first is None:
                first = t
            run += 1
            longest = max(longest, run)
            if run == count and stable is None:
                stable = t
        prev = t
    return first, stable, longest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--save-raw", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = DayVision(args.weights, device="cpu")
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    for _ in range(3):
        audit(model, np.zeros((512, 512, 3), np.uint8))
    with args.out.open("x", encoding="utf8") as f:
        for clip in args.clips:
            trace = json.loads((clip / 'trace.json').read_text(encoding='utf-8-sig'))
            for row in trace['rows']:
                t = row['t']
                path = clip / f'{t}.png'
                if not path.exists():
                    raise FileNotFoundError(path)
                rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                info, raw = audit(model, rgb)
                nav = row.get('nav', {})
                seed = trace.get('seed', trace.get('spec', {}).get('seed'))
                info.update(clip=clip.name, tick=t, seed=seed, weights=digest,
                            nav_source=nav.get('source'), nav_box=nav.get('box'))
                if args.save_raw:
                    dest = args.out.parent / f'{clip.name}_{t}_raw.npy'
                    with dest.open('xb') as blob:
                        np.save(blob, raw, allow_pickle=False)
                print(json.dumps(info), file=f)
            f.flush()
            print(clip.name, flush=True)


if __name__ == "__main__":
    main()
