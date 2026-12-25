"""Replay screening on independently labelled frames and early event windows."""
from collections import defaultdict
import json

import numpy as np
from PIL import Image

from mc_rl.day_navigation import Step, WaterState
from mc_rl.depth_gate import suspect
from mc_rl.graded_agent import grade
from mc_rl.terrain_observation import observe
from scripts.depth_compare import save
from scripts.depth_gpu import OUT, frames, read


def main():
    depths = {r['file']:r['height'] for r in read(OUT/'da2mc_amp.csv')}
    rows = []
    events = defaultdict(list)
    for r,path in frames():
        raw = r.get('s',r)
        state = {k:float(raw[k]) for k in 'x y z yaw pitch sky light life'.split()}
        state.update(air=300, ticks=float(raw.get('ticks',raw.get('tick'))))
        pose = Step.here(state)
        view = observe(np.asarray(Image.open(path)),state,pose,None,WaterState(),1.8,rgb=True)
        level,reason = grade(view,pose)
        tag = suspect(level,reason,pose)
        veto = level in ('block','emergency')
        h = float(depths[r['file']]) if depths[r['file']] else None
        row = dict(file=r['file'],sample=r['sample'],drop=r.get('drop'),group=r.get('group'),
                   lead=int(r['event'])-int(r['tick']) if r['sample']=='early' else None,
                   level=level, reason=reason, trigger=tag, veto=veto, height=h,
                   alert=bool(tag and h is not None and h>=2))
        rows.append(row)
        if row['group']:
            events[row['group']].append(row)
    save(OUT/'screen_frames.csv',rows)
    def first(group, pred):
        return max((x['lead'] for x in group if pred(x)),default=0)
    results = [dict(event=k,rule=first(g,lambda x:x['veto']),
                    suspect=first(g,lambda x:x['trigger']),
                    depth=first(g,lambda x:x['alert']),
                    combined=first(g,lambda x:x['alert'] or x['veto']))
               for k,g in events.items()]
    save(OUT/'screen_events.csv',results)
    print(results)
    for sample in ('early','interval','safe','high'):
        selected = [x for x in rows if (x['sample']=='interval' and x['drop']=='0'
                    if sample=='safe' else x['sample']==sample)]
        print(sample,len(selected),{k:sum(bool(x[k]) for x in selected)
                                     for k in ('veto','trigger','alert')})
    for field in ('rule','suspect','depth','combined'):
        print(field,sum(r[field]>0 for r in results),len(results))


if __name__=='__main__':
    main()
