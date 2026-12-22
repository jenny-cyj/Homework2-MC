"""Supplementary controls for the downward-facing pursuit case, selected by motion only."""
import argparse
import json
import math
import shutil

import numpy as np
from PIL import Image
import torch

from scripts.depth_compare import geometry, save, DROP, v2, MOVES
from scripts.depth_infer import BASE, REVIEW, SAMPLES, MODELS, check_assets, digest, predictor, read
from scripts.terrain_diagnosis import BASE as REPLAYS, timeline, distance


def stable(seq,action):
    """Verify progress in the original direction and stable height for 24 ticks."""
    if len(seq)!=4 or action not in MOVES:
        return False
    s = seq[0]
    if not 44.9<=s['pitch']<=75.1 or any(a['ticks']-s['ticks']!=i*8 for i,a in enumerate(seq)):
        return False
    if any(abs(s['y']-a['y'])>2 or a['life']<s['life'] for a in seq):
        return False
    angle = math.radians(s['yaw'])
    dx, dz = seq[2]['x']-s['x'],seq[2]['z']-s['z']
    forward = dz*math.cos(angle)-dx*math.sin(angle)
    lateral = dx*math.cos(angle)+dz*math.sin(angle)
    return forward>=1.25 and abs(lateral)<.75


def close_event(seed,source,s,falls,records):
    for r in falls:
        if r['seed']==seed and r['version']==source and abs(int(r['event'])-s['ticks'])<120:
            return True
    return any(r['seed']==seed and (distance(s,r)<3 or
               (source==r['source'] and abs(s['ticks']-r['tick'])<120)) for r in records)


def select(root):
    rgb = root/'rgb'
    rgb.mkdir(parents=True,exist_ok=False)
    records = []
    falls = read(SAMPLES/'fall_windows.csv')
    used = set(r['file'] for r in falls+read(SAMPLES/'cases.csv'))

    def add(name,source,seed,seq,action,path=None,frame=None):
        if name in used or not stable(seq,action):
            return
        s = seq[0]
        if close_event(seed,source,s,falls,records):
            return
        target = rgb/name
        if path is not None:
            shutil.copyfile(path,target)
        else:
            Image.fromarray(frame()).save(target,compress_level=1)
        row = dict(file=name,source=source,seed=seed,tick=int(s['ticks']),action=action,
                   move16=round(distance(s,seq[2]),3),dy24=round(seq[3]['y']-s['y'],3),
                   min_life=min(a['life'] for a in seq),sha256=digest(target))
        row.update({k:s[k] for k in ('pitch','yaw','x','y','z','life','sky','light')})
        records.append(row)

    for r in read(SAMPLES/'frames.csv'):
        if r['stage']=='hunt' and float(r['pitch'])>=44.9 and r['action'] in MOVES:
            states,_ = timeline(r['version'],r['seed'])
            i = int(r['index'])
            add(r['file'],r['version'],r['seed'],states[i:i+4],r['action'],SAMPLES/'rgb'/r['file'])
    for path in sorted(REPLAYS.glob('control_*/replays/*_820[5-8].npz')):
        version = path.parent.parent.name[8:]
        if version not in ('eat','hunt','hunt_guard'):
            continue
        with np.load(path,allow_pickle=False) as z:
            trace = json.loads(str(z['meta']))['trace']
            for i,s in enumerate(trace[:-3]):
                if s['pitch']<44.9:
                    continue
                seed = path.stem[-4:]
                name = f"{version}_{seed}_{int(s['ticks'])}.png"
                add(name,version,seed,trace[i:i+4],trace[i+1]['macro'],frame=lambda:z['frames'][i])
    look = REVIEW/'lookdown'
    for r in read(look/'nav_results/historical.csv'):
        if r['old'] not in MOVES or float(r['pitch'])<44.9:
            continue
        image = look/r['frame']
        trace = read(image.parent/'steps.csv')
        i, = [i for i,a in enumerate(trace) if int(float(a['ticks']))==int(r['tick'])]
        if r['old']!=trace[i]['action']:
            raise ValueError('Action mismatch')
        seq = [{k:float(a[k]) for k in ('x','y','z','life','pitch','yaw','ticks','sky','light')}
               for a in trace[i:i+4]]
        name = r['frame'].replace('/','_')
        add(name,str(image.parent.relative_to(look)),r['seed'],seq,r['old'],image)
    save(root/'controls.csv',records)


def measure(root):
    rows = read(root/'controls.csv')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    for model in MODELS:
        predict = predictor(model)
        for r in rows:
            path = root/'rgb'/r['file']
            if digest(path)!=r['sha256']:
                raise ValueError(r['file'])
            with Image.open(path) as im:
                image = im.convert('RGB')
            if model==MODELS[0]:
                r.update(v2(np.asarray(image),r))
            z = predict(image)
            drop,_ = geometry(z,float(r['pitch']))
            r[model+'_depth'] = drop
            r[model+'_drop'] = int(drop is not None and drop>=DROP)
            np.save(root/(model+'_'+path.stem+'.npy'),z,allow_pickle=False)
        del predict
    save(root/'scores.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--select-only',action='store_true')
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error('Invalid run name')
    root = BASE/args.run/'tilt_controls'
    if not (root/'controls.csv').exists():
        select(root)
    if not args.select_only:
        check_assets()
        measure(root)
        shutil.copyfile(__file__,root/'depth_tilt.py')
