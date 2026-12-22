"""Train both local BC policies on identical raw windows, grouped by world."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.chase_features import ACTIONS, FEATURES
from mc_rl.temporal_chase import Policy, History, LENGTH, load_model
from scripts.check_chase_fit import metrics
from scripts.prepare_pursuit import OUT


def sequences(data):
    history = History()
    for i,t in enumerate(data['ticks']):
        if not data['visible'][i]:
            history = History()
            continue
        window = history.append(int(t),data['x'][i])
        if data['eligible'][i]:
            yield window, ACTIONS.index(data['actions'][i]), int(t), bool(data['after'][i])


def dataset(records, split):
    rows, totals, by_episode = [], Counter(), {}
    for record in records:
        if record['split'] != split:
            continue
        path = OUT/record['file']
        assert sha256(path.read_bytes()).hexdigest() == record['sha256']
        with np.load(path,allow_pickle=False) as archive:
            data = dict(archive)
        totals.update(episodes=1, raw=len(data['ticks']), selected=int(data['selected'].sum()),
                      visible=int(data['visible'].sum()), after=int(data['after'].sum()),
                      after_missing=int((data['after'] & ~data['visible']).sum()))
        seq = list(sequences(data))
        by_episode[record['tag']] = len(seq)
        rows.extend((*r,record['seed'],record['tag']) for r in seq)
    x,y,t,after,seeds,tags = map(np.array,zip(*rows))
    assert np.isfinite(x).all() and len(set(zip(tags,t))) == len(rows)
    np.savez_compressed(OUT/(split+'.npz'), x=x,y=y,ticks=t,after=after,seed=seeds,tag=tags,
                        features=FEATURES+('valid',),actions=ACTIONS)
    summary = dict(totals, examples=len(y),maps=len(set(seeds)), post_strike=int(after.sum()),
                   post_move=int((after & (y!=ACTIONS.index('attack'))).sum()),
                   actions=Counter(ACTIONS[i] for i in y), by_episode=by_episode,
                   histories=int((x[:,:,-1].sum(1)>1).sum()))
    return torch.from_numpy(x),torch.from_numpy(y),seeds,after,summary


def scores(truth,pred):
    row = metrics(truth,pred)
    mat = np.array(row['confusion'])
    denom = mat.sum(0)+mat.sum(1)
    row['macro_f1'] = float((2*mat.diagonal()/denom.clip(1))[mat.sum(1)>0].mean())
    row['precision'] = row['attack_hits']/max(row['attack_predictions'],1)
    row['recall'] = row['attack_hits']/max(row['attack_true'],1)
    return row


def train_policy(kind, x, y, seeds, init_seed):
    torch.manual_seed(init_seed)
    model = Policy(kind)
    model.mean.copy_(x[:,-1,:-1].mean(0))
    model.scale.copy_(x[:,-1,:-1].std(0).clamp_min(.05))
    _, inverse, sizes = np.unique(seeds,return_inverse=True,return_counts=True)
    weights = torch.from_numpy(sizes[inverse].astype('float32')).rsqrt()*torch.bincount(y)[y].float().rsqrt()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.005)
    for _ in range(100):
        loss = (F.cross_entropy(model(x),y,reduction='none')*weights).sum()/weights.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def fit(kind, x, y, seeds, val, truth, maps, after):
    model = train_policy(kind,x,y,seeds,42)
    path = OUT/(kind+'.pt')
    torch.save(dict(kind=kind,features=FEATURES,length=LENGTH,actions=ACTIONS,
                    training_sha256=sha256((OUT/'train.npz').read_bytes()).hexdigest(),
                    weights=model.state_dict()),path)
    with torch.inference_mode():
        check = load_model(path)
        logits = check(val)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(model(val),logits)
        pred = logits.argmax(-1)
        move = after & (truth.numpy()!=ACTIONS.index('attack'))
        return dict(sha256=sha256(path.read_bytes()).hexdigest(),train=scores(y,check(x).argmax(-1)),
                    val=scores(truth,pred),post_move=scores(truth[move],pred[move]) if move.any() else None,
                    by_map={str(s):scores(truth[maps==s],pred[maps==s]) for s in np.unique(maps)})


def main():
    torch.set_num_threads(1)
    records = json.loads((OUT/'index.json').read_text())
    assert not {r['seed'] for r in records if r['split']=='train'} & {
        r['seed'] for r in records if r['split']=='val'}
    x,y,seeds,_,train = dataset(records,'train')
    val,truth,maps,after,valid = dataset(records,'val')
    report = dict(train=train,val=valid,actions=ACTIONS,
                  majority=scores(truth,torch.full_like(truth,torch.bincount(y).argmax())))
    for split in ('train','val'):
        print(split,{k:v for k,v in report[split].items() if k!='by_episode'})
    for kind in ('mlp','gru'):
        report[kind] = fit(kind,x,y,seeds,val,truth,maps,after)
        print(kind,{k:v for k,v in report[kind]['val'].items() if k!='confusion'})
    (OUT/'fit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
