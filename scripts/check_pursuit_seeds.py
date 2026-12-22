"""Repeat the fixed fit with and without new episodes. Never overwrite trial weights."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_pursuit import train_policy, scores, OUT, ACTIONS
from scripts.collect_pursuit import SEEDS
from mc_rl.temporal_chase import load_model


def main():
    torch.set_num_threads(1)
    with np.load(OUT/'train.npz') as data:
        x,y,seeds = torch.from_numpy(data['x']),torch.from_numpy(data['y']),data['seed']
    with np.load(OUT/'val.npz') as data:
        val,truth = torch.from_numpy(data['x']),torch.from_numpy(data['y'])
        after = data['after'] & (data['y']!=ACTIONS.index('attack'))
    rows = []
    for kind in ('mlp','gru'):
        for added in (False,True):
            keep = np.ones(len(y),bool) if added else ~np.isin(seeds,SEEDS)
            for init_seed in range(42,47):
                model = train_policy(kind,x[keep],y[keep],seeds[keep],init_seed)
                with torch.inference_mode():
                    logits = model(val)
                    if init_seed==42 and added:
                        torch.testing.assert_close(logits,load_model(OUT/(kind+'.pt'))(val))
                    pred = logits.argmax(-1)
                    result = scores(truth,pred)
                    rows.append(dict(kind=kind,added=added,init_seed=init_seed,
                                     train=int(keep.sum()),correct=result['correct'],
                                     macro_f1=result['macro_f1'],accuracy=result['accuracy'],
                                     post_move_accuracy=float((truth[after]==pred[after]).float().mean())))
            print(kind,added,{metric:round(float(np.mean([r[metric] for r in rows[-5:]])),4)
                              for metric in ('accuracy','macro_f1','post_move_accuracy')},flush=True)
    (OUT/'initializations.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
