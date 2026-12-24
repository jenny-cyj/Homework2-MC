"""Cache common RGB detector output on frozen 72-trial traces."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_navigation import BASE, check_plan, check, read
from scripts.rgb_hunt import ARM, RUN, schedule
from scripts.hunt_series import key

CACHE = BASE/'track_offline'
WEIGHT = ROOT/'weights/prey.torchscript'


def trials():
    for version,run in ((ARM,RUN),('T1','t1_hunt_v1'),('T2','t2_hunt_v1')):
        plan = check_plan(BASE/run)
        check(plan['cases']==schedule(version),run)
        for case in plan['cases']:
            folder = BASE/run/key(case)
            yield folder,read(folder/'result.json')['rows']


def rgb(folder,t):
    with Image.open(folder/f'{t}.png') as im:
        return np.array(im)


def fingerprint(folder):
    return sha256(WEIGHT.read_bytes()+(folder/'result.json').read_bytes()).hexdigest()


if __name__=='__main__':
    from mc_rl.day_vision import DayVision
    from mc_rl.prey_guard import GuardedPrey
    detector = GuardedPrey(DayVision(WEIGHT,device='cuda'))
    CACHE.mkdir(exist_ok=True)
    for folder,rows in trials():
        path = CACHE/(folder.name+'.json')
        digest = fingerprint(folder)
        if path.exists() and read(path)['digest']==digest:
            continue
        boxes = [detector.candidates(rgb(folder,r['t']),.16) for r in rows]
        path.write_text(json.dumps(dict(digest=digest,boxes=boxes)))
        print(folder.name,len(rows),flush=True)
