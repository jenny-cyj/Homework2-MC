"""Locate pickup examples and compare the previous pilot on the same validation rows."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_pursuit import episodes, OUT
from scripts.train_pursuit import scores
from mc_rl.local_chase import network
from mc_rl.temporal_chase import ACTIONS, load_model


def pickups(records):
    # Only milestones with actual meat in inventory. Keep even missing detections
    # as references into the original RGB, outside the visible-prey BC labels.
    paths = {tag:path for tag,_,path in episodes()}
    examples = []
    for row in records:
        path = paths[row['tag']]
        meta = json.loads((path/'episode.json').read_text())
        tick = meta['milestones'].get('meat1')
        if not tick or meta['collected'].get('meat',0) <= 0:
            continue
        with np.load(OUT/row['file']) as archive:
            data = dict(archive)
        times = data['ticks']
        ids = np.flatnonzero((times < tick) & (times >= tick-96))
        attacks = ids[data['actions'][ids]=='attack']
        if not len(attacks):
            continue
        last = attacks[-1]
        frames = []
        for i in ids[ids>=last]:
            frames.append(dict(index=int(i), tick=int(times[i]), action=str(data['actions'][i]),
                               visible=bool(data['visible'][i]), eligible=bool(data['eligible'][i])))
        examples.append(dict(tag=row['tag'],split=row['split'],seed=row['seed'],source=str(path.relative_to(ROOT)),
                             meat1=tick,frames=frames))
    (OUT/'pickup_examples.json').write_text(json.dumps(examples,indent=2))
    for split in ('train','val'):
        rows = [r for r in examples if r['split']==split]
        moves = [f for r in rows for f in r['frames'][1:]]
        print(split,len(rows),'first meat sequences,',len(moves),'post-strike decisions,',
              sum(f['visible'] for f in moves),'visible,',Counter(f['action'] for f in moves))


@torch.inference_mode()
def compare():
    legacy = OUT.parent/'p0/safety/chase/offline_probe.pt'
    if not legacy.exists():
        return
    old = network()
    old.load_state_dict(torch.load(legacy,weights_only=True,map_location='cpu'))
    with np.load(OUT/'val.npz') as data:
        x = torch.from_numpy(data['x'])
        y = torch.from_numpy(data['y'])
        after = data['after']
    report = {}
    for name in ('old','mlp','gru'):
        preds = (old(x[:,-1,:-1]) if name=='old' else load_model(OUT/(name+'.pt'))(x)).argmax(-1)
        mask = after & (y.numpy()!=ACTIONS.index('attack'))
        report[name] = dict(val=scores(y,preds),post_move=scores(y[mask],preds[mask]))
        print(name, *(report[name][k]['correct'] for k in ('val','post_move')))
    (OUT/'same_validation.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    pickups(json.loads((OUT/'index.json').read_text()))
    compare()
