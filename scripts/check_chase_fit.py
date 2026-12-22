"""Offline BC feasibility check, never selects or loads a model in submission.py."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.chase_features import ACTIONS, FEATURES
from mc_rl.local_chase import network
from mc_rl.macros import MACRO_INDEX

DATA = ROOT/'runs/route4/p0/safety/chase'


def select_pursuit(split):
    """Use future expert actions for offline selection only, never as network inputs."""
    ready=ROOT/'runs/teacher_v2/ready'
    manifest=json.loads((ready/'manifest.json').read_text())
    attacks={}
    for row in manifest['files']:
        name=row['file']
        episode,task=name.split('_')[:2]
        if row['split']!=split or task not in ('hunt','eat'):
            continue
        with np.load(ready/name) as demo:
            attacks.setdefault(episode,[]).extend(
                demo['ticks'][demo['labels']==MACRO_INDEX['attack']].tolist())
    with np.load(DATA/(split+'.npz')) as d:
        keep=np.array([any(0<=t-int(tick)<=160 for t in attacks[name.split('_')[0]])
                       for name,tick in zip(d['source'],d['ticks'])])
        np.savez_compressed(DATA/(split+'_pursuit.npz'),
                            **{k:d[k] if k in ('features','actions') else d[k][keep]
                               for k in d.files})


def load(split):
    select_pursuit(split)
    with np.load(DATA/(split+'_pursuit.npz')) as d:
        assert list(d['actions'])==list(ACTIONS) and list(d['features'])==list(FEATURES)
        x,y,seed = d['x'],d['y'],d['seed']
        assert len(y)==len(set(zip(d['source'],d['frame'])))
        assert x.shape==(len(y),len(FEATURES)) and np.isfinite(x).all()
        return torch.from_numpy(x),torch.from_numpy(y),seed


def metrics(y, pred):
    attack=ACTIONS.index('attack')
    hits=int(((y==attack)&(pred==attack)).sum())
    table=torch.bincount(y*len(ACTIONS)+pred,minlength=len(ACTIONS)**2).reshape(
        len(ACTIONS),len(ACTIONS))
    return dict(n=len(y), correct=int((y==pred).sum()), accuracy=float((y==pred).float().mean()),
                attack_hits=hits,attack_true=int((y==attack).sum()),
                attack_predictions=int((pred==attack).sum()), confusion=table.tolist())


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    x,y,seeds=load('train')
    val,truth,test_seeds=load('val')
    assert not set(seeds)&set(test_seeds)
    net=network()
    # Inverse square root reduces repeated-label and repeated-map dominance.
    _,maps,sizes=np.unique(seeds,return_inverse=True,return_counts=True)
    weights=torch.from_numpy(sizes[maps].astype('float32')).rsqrt()*torch.bincount(y)[y].float().rsqrt()
    opt=torch.optim.AdamW(net.parameters(),lr=.008)
    for _ in range(100):
        loss=(F.cross_entropy(net(x),y,reduction='none')*weights).sum()/weights.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    path=DATA/'offline_probe.pt'
    torch.save(net.state_dict(),path)
    check=network()
    check.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    with torch.inference_mode():
        assert torch.isfinite(check(val)).all()
        torch.testing.assert_close(net(val),check(val))
        pred=check(val).argmax(-1)
        report=dict(actions=ACTIONS,train=metrics(y,net(x).argmax(-1)),
                    val=metrics(truth,pred),
                    majority=metrics(truth,torch.full_like(truth,torch.bincount(y).argmax())),
                    by_map={str(s):metrics(truth[test_seeds==s],pred[test_seeds==s])
                            for s in np.unique(test_seeds)})
    (DATA/'probe.json').write_text(json.dumps(report,indent=2))
    for key in ('train','val','majority'):
        print(key,{k:v for k,v in report[key].items() if k!='confusion'})


if __name__=='__main__':
    main()
