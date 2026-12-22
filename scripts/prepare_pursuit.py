"""Restore unfiltered decision sequences around strikes and meat pickups."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_pursuit import OUT as DEMOS, SEEDS
from scripts.prepare_chase import CudaVision, READY, WEIGHT
from mc_rl.chase_features import ACTIONS, FEATURES, chase_features
from mc_rl.day_vision import DayVision
from mc_rl.features import VECTOR_NAMES
from mc_rl.hunter import choose_prey
from mc_rl.macros import MACROS
from mc_rl.prey_guard import GuardedPrey

OUT = DEMOS.parent


def episodes():
    manifest = json.loads((READY/'manifest.json').read_text())
    for row in manifest['episodes']:
        if row['tag'].split('_')[1] in ('hunt','eat'):
            yield row['tag'], row['split'], ROOT/row['source']
    for path in sorted((DEMOS/'raw').glob('*_hunt_*/episode.json')):
        if int(path.parent.name.split('_')[-1]) in SEEDS:
            yield path.parent.name, 'train', path.parent


def windows(ticks, actions, milestones):
    selected = np.zeros(len(ticks), bool)
    after = selected.copy()
    for t in ticks[actions == 'attack']:
        selected |= (ticks >= t-200) & (ticks <= t+96)
        after |= (ticks > t) & (ticks <= t+96)
    for name,t in milestones.items():
        if name.startswith('meat') and t is not None:
            selected |= (ticks >= t-120) & (ticks < t)
    return selected, after


def extract(detector, path):
    parts, times, actions = [], [], []
    for chunk in sorted(path.glob('*.npz')):
        with np.load(chunk, allow_pickle=False) as data:
            parts.append((chunk, len(times)))
            times.extend(data['ticks'])
            actions.extend(MACROS[int(a)] for a in data['labels'])
    ticks, actions = np.asarray(times), np.asarray(actions)
    meta = json.loads((path/'episode.json').read_text())
    assert len(times) == meta['samples'] and (np.diff(ticks)>0).all()
    selected, after = windows(ticks,actions,meta['milestones'])
    visible, eligible = np.zeros_like(selected), np.zeros_like(selected)
    x = np.zeros((len(times),len(FEATURES)),np.float32)
    heading = None
    misses = 0
    last = -2
    for chunk, start in parts:
        with np.load(chunk,allow_pickle=False) as data:
            vecs = data['vec']
            ids = np.flatnonzero(selected[start:start+len(vecs)])
            if not len(ids):
                continue
            images = data['pov']
        for j in ids:
            i = start+j
            if last+1 != i or ticks[i]-ticks[last]>16:
                heading, misses = None, 0
            last = i
            vec, im = vecs[j], images[j]
            yaw = math.degrees(math.atan2(*vec[len(VECTOR_NAMES):len(VECTOR_NAMES)+2]))
            box = choose_prey(detector.candidates(im,.16),yaw,heading)
            if box is None:
                misses += 1
                if misses >= 2:
                    heading = None
                continue
            heading, misses = box[-1], 0
            visible[i] = True
            state = dict(pitch=float(vec[8])*90, stuck=float(vec[15])*8)
            x[i] = chase_features(im,state,box)
            eligible[i] = (vec[3]*300 >= 292 and not x[i,8] and actions[i] in ACTIONS
                           and not (x[i,7] and actions[i] in ('forward','forward_jump')))
    return dict(ticks=ticks,actions=actions,x=x,selected=selected,after=after,
                visible=visible,eligible=eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    detector = GuardedPrey(CudaVision() if args.cuda else DayVision(WEIGHT))
    key = sha256(WEIGHT.read_bytes() + str(args.cuda).encode())
    for name in [Path(__file__), *(ROOT/'mc_rl'/n for n in
                 ('chase_features.py','day_vision.py','hunter.py','day_safety.py','prey_guard.py'))]:
        key.update(name.read_bytes())
    cache = OUT/'cache'/key.hexdigest()[:16]
    cache.mkdir(exist_ok=True,parents=True)
    records = []
    for tag,split,path in episodes():
        dest = cache/(tag+'.npz')
        if not dest.exists():
            data = extract(detector,path)
            np.savez_compressed(dest,**data)
            print(tag, *(int(data[k].sum()) for k in ('selected','visible','eligible')),flush=True)
        records.append(dict(tag=tag,seed=int(tag.split('_')[-1]),split=split,
                            file=str(dest.relative_to(OUT)), sha256=sha256(dest.read_bytes()).hexdigest()))
    (OUT/'index.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    main()
