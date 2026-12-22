"""Build a local, visible-target BC pilot without feeding privileged labels to the student."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.chase_features import ACTIONS, FEATURES, chase_features
from mc_rl.day_vision import DayVision, decode
from mc_rl.features import VECTOR_NAMES
from mc_rl.hunter import choose_prey
from mc_rl.macros import MACROS
from mc_rl.prey_guard import GuardedPrey

READY = ROOT/'runs/teacher_v2/ready'
OUT = ROOT/'runs/route4/p0/safety/chase'
WEIGHT = ROOT/'weights/prey.torchscript'


class CudaVision:
    # Optional offline acceleration; match the CPU preprocessing and NMS.
    def __init__(self):
        self.model = torch.jit.load(str(WEIGHT),map_location='cuda').eval()

    @torch.inference_mode()
    def candidates(self, pov, threshold):
        t = torch.from_numpy(np.ascontiguousarray(pov.transpose(2,0,1)))
        return decode(self.model(t.cuda().unsqueeze(0).float()/255)[0].cpu().numpy(),threshold)


def prepare(manifest, split, detector):
    """Match only visible targets. Reset temporal context across cleaned-out gaps."""
    x, labels, source, seeds, ticks, frames = [], [], [], [], [], []
    stats = Counter()
    last = heading = None
    missed = 0
    for row in sorted(manifest['files'], key=lambda r:r['file']):
        name = row['file']
        episode, task, seed = name.split('_')[:3]
        if row['split'] != split or task not in ('hunt','eat'):
            continue
        path = READY/name
        assert sha256(path.read_bytes()).hexdigest() == row['sha256'], path
        with np.load(path, allow_pickle=False) as d:
            images, vectors, actions, times = (d[k] for k in ('pov','vec','labels','ticks'))
        for i,(im,vec,macro,tick) in enumerate(zip(images,vectors,actions,times)):
            tick = int(tick)
            if last != (episode,tick-8):
                heading = None
                missed = 0
            last = (episode,tick)
            action = MACROS[int(macro)]
            stats['all'] += 1
            stats['all_attack'] += int(action=='attack')
            if action not in ACTIONS or vec[3]*300 < 292:
                heading = None
                continue
            yaw = math.degrees(math.atan2(*vec[len(VECTOR_NAMES):len(VECTOR_NAMES)+2]))
            box = choose_prey(detector.candidates(im,.16),yaw,heading)
            if box is None:
                missed += 1
                if missed >= 2:
                    heading = None
                continue
            missed = 0
            heading = box[-1]
            s = {'pitch':float(vec[8])*90,'stuck':float(vec[15])*8}
            features = chase_features(im,s,box)
            # Visible water and lava are handled by the outer safety controller.
            # The saved vector contains relative height only, not absolute Y.
            if features[8] or (features[7] and action in ('forward','forward_jump')):
                stats['vetoed'] += 1
                continue
            x.append(features)
            labels.append(ACTIONS.index(action))
            source.append(name)
            seeds.append(int(seed))
            frames.append(i)
            ticks.append(tick)
        if stats['all']%500 < len(images):
            print(split, name, stats['all'],len(x),flush=True)
    assert x and np.isfinite(x).all()
    np.savez_compressed(OUT/(split+'.npz'), x=np.stack(x), y=labels, source=source,
                        frame=frames, seed=seeds, ticks=ticks, actions=ACTIONS, features=FEATURES)
    return dict(stats, kept=len(x), maps=sorted(set(seeds)),
                actions=Counter(ACTIONS[a] for a in labels),
                attack_maps=sorted({seed for seed,a in zip(seeds,labels) if ACTIONS[a]=='attack'}))


if __name__ == '__main__':
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((READY/'manifest.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda',action='store_true')
    args = parser.parse_args()
    detector=GuardedPrey(CudaVision() if args.cuda else DayVision(WEIGHT))
    summary={s:prepare(manifest,s,detector) for s in ('train','val')}
    assert not set(summary['train']['maps']).intersection(summary['val']['maps'])
    summary['device']='cuda' if args.cuda else 'cpu'
    summary['prey_sha256']=sha256(WEIGHT.read_bytes()).hexdigest()
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
