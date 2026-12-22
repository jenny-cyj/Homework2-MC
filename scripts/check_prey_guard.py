"""Development diagnostic. The wolf boxes in this replay informed the filter."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] = '1'

import json
import cv2
import numpy as np

from sample_animals import OUT
from train_trunk_yolo import OUT as WOOD
os.environ["YOLO_CONFIG_DIR"] = str(WOOD / "config")
from hunt_study import RUN, TRACK
from mc_rl.hunter import choose_prey
from mc_rl.prey_guard import GuardedPrey, wolf_like
from mc_rl.wood_runs import PREY
from mc_rl.yolo_trunk import YoloTrunk


def check_labels(split):
    rejected = total = 0
    for path in (OUT/'data/labels'/split).glob('*.txt'):
        frame = cv2.imread(str(OUT/split/(path.stem+'.png')))[:,:,::-1]
        for line in path.read_text().splitlines():
            total += 1
            rejected += wolf_like(frame, list(map(float, line.split()))[1:])
    print(split, 'rejected', rejected, 'of', total)


def check_encounter():
    actions = json.loads((RUN/'hunt_8205.trace').read_text())
    with np.load(RUN/'replays/hunt_8205.npz') as d:
        frames = d['frames']
        obs = json.loads(str(d['meta']))['trace']
    detector = GuardedPrey(YoloTrunk(PREY))
    # Manually reviewed encounter, including shots after the first strike.
    wolf = [i for i,(_,_,phase,_) in enumerate(actions) if i >= 128 and phase in TRACK]
    print('rejected original wolf boxes',sum(wolf_like(frames[i],actions[i][3]) for i in wolf), 'of',len(wolf))
    kept = []
    for i in wolf:
        candidates = detector.candidates(frames[i],.16)
        target = choose_prey(candidates,obs[i]['yaw'],None)
        if target is not None:
            kept.append(i)
    print('frames still yielding a fresh target',kept)


if __name__ == '__main__':
    for split in ('train','val'):
        check_labels(split)
    check_encounter()
