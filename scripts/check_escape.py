"""Independent check of inference, input boundaries and recorded evaluation."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.escape_layouts import check_seed
from scripts.escape_reuse import reused
from scripts.escape_paths import witness
from scripts.escape_trial import WalkScore
from mc_rl.target_metrics import TargetMetrics


def check(roots):
    models={}
    seen={}
    totals=Counter()
    for root in roots:
        for path in sorted((root/'episodes').glob('*/*/result.json')):
            if reused(path.parent):
                continue
            job=json.loads(path.with_name('spec.json').read_text())
            res=json.loads(path.read_text())
            seed=job['seed']
            check_seed(seed)
            split='dev' if job['group'] in ('dev','penalty','stride','recheck','initial','pilot') else job['group']
            if split=='bank_guard':
                split='bank_dev'
            if split=='penalty_valid':
                split='valid'
            key=(job['task'],seed)
            assert seen.setdefault(key,split)==split,(path,'split overlap')
            for key in ['arm','seed','group','lane','variant','task']:
                assert res[key]==job[key]
            start=res['start']
            expected=job.get('pose') or [.5,64,.5,job['yaw'],0]
            if job['task']=='E5':
                assert math.dist([start[k] for k in ('x','y','z')],expected[:3])<=.08
                assert abs((start['yaw']-expected[3]+180)%360-180)<.3
                assert abs(start['pitch']-expected[4])<.3
                assert (start['life'],start['air'])==(20,300)
            else:
                if math.dist([start[k]for k in ('x','y','z')],expected[:3])>=.12:
                    assert job.get('pose'),(path,'pose')
                    totals['off_requested_spawn']+=1
                assert abs((start['yaw']-expected[3]+180)%360-180)<.3
                assert abs(start['pitch']-expected[4])<.3
                assert (start['life'],start['air'])==(20,300)
            rows=list(map(json.loads,path.with_name('trace.jsonl').read_text().splitlines()))
            assert len(rows)==res['ticks']<=job['limit']
            assert all(start[k]==rows[0][k] for k in start)
            if job['arm'].startswith('ppo'):
                file=Path(job['model'])
                key=job['sha256']
                if key not in models:
                    assert hashlib.sha256(file.read_bytes()).hexdigest()==key
                    models[key]=torch.jit.load(str(file),map_location='cpu').eval()
                assert res['model_sha256']==key
            if job['task']=='E1':
                if not job.get('pose'):
                    assert list(map(list,witness(job)))==job['walk_check']
                judge=WalkScore(job,start)
            else:
                from scripts.escape_special_score import Judge
                judge=Judge(job,start)
            audit=TargetMetrics()
            for i,row in enumerate(rows):
                assert row['t']==i
                post=rows[i+1] if i+1<len(rows) else res['end']
                audit.step(row,post,dict.fromkeys(row['keys'],1))
                assert row['stalled']==audit.stalled
                nav=row['nav']
                if job['task']=='E1':
                    judge.step(i+1,post,audit.stalled)
                    if nav.get('active'):
                        assert not set(row['keys'])-{'forward','jump','back','left','right'}
                        assert row['place']=='none' and row['equip']=='none'
                else:
                    if job['task']!='E2':
                        judge.observe(row,post,None)
                    judge.step(i+1,post,audit.stalled)
                if nav.get('dropped_place'):
                    assert job.get('drop_first_place')==1 and row['place']=='none'
                    totals['injected_drops']+=1
                if nav.get('active') and job['task']=='E3' and 'attack' in row['keys']:
                    assert abs(row['pitch'])<2,(path,i,'digging at feet')
                if not nav.get('decision') or not job['arm'].startswith('ppo'):
                    continue
                x=torch.tensor(nav['features'],dtype=torch.float32)
                with torch.no_grad():
                    logits=models[job['sha256']](x[None])[0][0].numpy()
                assert np.allclose(nav['logits'],logits,atol=1e-4),path
                assert nav['proposed']==int(logits.argmax())
                if nav.get('mask') is not None and nav['executed'] is not None:
                    assert nav['executed']==int(np.where(nav['mask'],-np.inf,logits).argmax()),path
                totals['model_decisions']+=1
            for k,v in judge.extra().items():
                if k=='event_observed' and job['task']=='E3' and k not in res:
                    assert v==(res['hits']>0)
                elif k not in ('first_view','after_view'):
                    assert res[k]==v,(path,k,res[k],v)
            if job['task']=='E5':
                if job['arm']!='u2':
                    first=res['first_hit']
                    assert res['trigger']==(first if first!=res['ticks'] else None),(path,'trigger')
                totals['attacked_games']+=int(res['hits']>0)
            assert res['min_hp']==min([r['life']for r in rows]+[res['end']['life']])
            assert res['cost']==(res['ticks'] if res['stable'] else job['limit'])
            assert res['stalls']==audit.summary()['stuck_events']
            totals['actual_games']+=1
            totals['ticks']+=len(rows)
            totals['extra_warm']+=int(res.get('extra_warm',0)>0)
    return dict(totals,seeds=len(seen),models=len(models))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('roots',nargs='+',type=Path)
    print(json.dumps(check(p.parse_args().roots)))
