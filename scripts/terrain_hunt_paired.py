"""Hold actual frames and movement requests fixed when changing the depth trigger."""
import argparse
from collections import Counter
from unittest.mock import patch

import numpy as np
from PIL import Image

from mc_rl.day_navigation import Step
from mc_rl.depth_gate import DepthGate, load_depth, suspect
from scripts.report_hunt_series import write_csv
from scripts.report_navigation import BASE, check_plan, check, read
from scripts.terrain_hunt import RUN, tilt30


def replay(dest, model):
    totals,details = [],[]
    for _,scene,arm in check_plan(dest)['cases']:
        path = dest/f'{scene}_{arm}'
        rows = read(path/'result.json')['rows']
        cache = {r['t']:r['nav']['depth']['height'] for r in rows
                 if r['nav'].get('depth',{}).get('status')=='call'}

        def infer(t,pitch):
            if t not in cache:
                with Image.open(path/f'{t}.png') as im:
                    cache[t] = model(np.asarray(im.convert('RGB')),pitch)
            return cache[t]

        gates = dict(D12=DepthGate(infer),D30=DepthGate(infer))
        counts = Counter()
        for r in rows:
            nav = r['nav']
            if 'proposed' not in nav:
                continue
            p = Step.here(dict(r,ticks=r['t']))
            item = dict(scene=scene,actual=arm,t=r['t'],pitch=p.pitch,risk=nav['risk'])
            for mode,gate in gates.items():
                with patch('mc_rl.depth_gate.suspect',tilt30 if mode=='D30' else suspect):
                    c = gate.check(r['t'],p,nav['proposed'],nav['level'],nav['risk'])
                if arm==mode:
                    check(all(nav['depth'].get(k)==c.get(k) for k in ('status','verdict','trigger')),item)
                item[mode]=c['status']
                item[mode+'_verdict']=c.get('verdict')
                counts[mode]+=int(c['status']=='call')
                counts[mode+'_alerts']+=int(c.get('verdict') in ('inspect','block'))
            item['height']=cache.get(r['t'])
            details.append(item)
        totals.append(dict(scene=scene,actual=arm,decisions=len(rows),**counts))
    write_csv(dest/'paired.csv',totals)
    write_csv(dest/'paired_frames.csv',details)
    print({k:sum(r[k] for r in totals) for k in ('decisions','D12','D30','D12_alerts','D30_alerts')})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',default=RUN)
    replay(BASE/p.parse_args().run,load_depth().infer)
