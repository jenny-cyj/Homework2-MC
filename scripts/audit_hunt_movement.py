"""Separate existing 512px expert hunt demos from no-attack approach trajectories."""
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.features import VECTOR_HAND_ITEMS, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES
from mc_rl.macros import MACRO_INDEX
from scripts.report_aim import OUT, write_csv


def expert():
    hand=len(VECTOR_NAMES)+2+len(VECTOR_INVENTORY_ITEMS)+VECTOR_HAND_ITEMS.index('wooden_sword')
    for episode in json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())['episodes']:
        if '_hunt_' not in episode['tag']:
            continue
        p=ROOT/episode['source']
        d=json.loads((p/'episode.json').read_text())
        parts=[]
        for file in d['chunks']:
            with np.load(p/file) as r:
                parts.append(np.column_stack((r['ticks'],r['vec'][:,hand],r['labels'])))
        ticks,armed,action=np.concatenate(parts).T
        meat=d['milestones'].get('meat1')
        attack=ticks[(action==MACRO_INDEX['attack']) & (armed>0)]
        first=int(attack[0]) if len(attack) else None
        yield dict(tag=episode['tag'],seed=d['seed'],split=episode['split'],armed=bool(armed.any()),
                   first_sword_attack=first,meat_at=meat,success=bool(d['collected'].get('meat')),
                   within600=(0<meat-first<=600 if meat and first is not None else False))


def approaches():
    for folder in ['handoff','handoff_h4','handoff_h4_fixed']:
        for path in sorted((OUT/folder).glob('*/result.json')):
            d=json.loads(path.read_text())
            history=d['teacher']
            trials=stalls=repeated=advances=0
            prev=False
            for a,b in zip(history,history[1:]):
                if (a['macro'] not in ('forward','forward_jump') or not a['nearest']
                        or a['nearest'][0]['distance']>12 or b['t']-a['t']!=8):
                    prev=False
                    continue
                trials+=1
                dist=((a['x']-b['x'])**2+(a['z']-b['z'])**2)**.5
                if dist<.35:
                    stalls+=1
                    repeated+=int(prev)
                if dist>=.35 and prev:
                    advances+=1
                prev=dist<.35
            yield dict(source=folder,seed=d['seed'],steps=d['search'],handover=bool(d['contact']),
                       forward=trials,stalls=stalls,consecutive_stalls=repeated,immediate_progress=advances)


if __name__=='__main__':
    demos=list(expert())
    guides=list(approaches())
    write_csv('h5_expert',demos)
    write_csv('h5_approach',guides)
    print(len(demos),len(set(a['seed'] for a in demos)),Counter((a['armed'],a['success']) for a in demos))
    struck=[a for a in demos if a['first_sword_attack'] is not None]
    print(len(struck),'attacked',sum(a['within600'] for a in struck),'meat within 600')
    for group in (guides,[a for a in guides if a['source']=='handoff_h4_fixed']):
        print(len(group),'guided',sum(a['handover'] for a in group),'handed over')
        print('steps',sum(a['forward'] for a in group),sum(a['stalls'] for a in group),'stalled',
              sum(a['consecutive_stalls']>0 for a in group),'runs with consecutive stalls')
