"""Run the gate on frozen T4C movement requests, without changing the trajectory."""
import argparse
from collections import Counter
from unittest.mock import patch
import json

import numpy as np
from PIL import Image

from mc_rl.day_navigation import Step
from mc_rl.depth_gate import load_depth, suspect
from scripts.depth_compare import save
from scripts.depth_gpu import OUT
from scripts.report_navigation import BASE, read


def replay(suffix):
    gate = load_depth()
    counts = Counter()
    trials,checks = [],[]
    for file in sorted((BASE/'graph_live_v1').glob('*_T4C/result.json')):
        d = read(file)
        gate.reset()
        sample = Counter(decisions=len(d['rows']))
        for r in d['rows']:
            nav = r['nav']
            if not nav.get('proposed'):
                continue
            p = Step.here(dict(r,ticks=r['t']))
            with Image.open(file.parent/f'{r["t"]}.png') as image:
                frame = np.asarray(image.convert('RGB'))
            out = gate.check(frame,p,nav['proposed'],nav['level'],nav['risk'])
            sample.update(['moves',out['status']])
            if 'trigger' in out:
                sample.update(['by_'+out['trigger']])
            if 'verdict' in out:
                sample.update([out['verdict']])
            checks.append(dict(trial=file.parent.name,t=r['t'],risk=nav['risk'],
                               **{k:out.get(k) for k in ('status','trigger','verdict','height','ms')}))
        counts.update(sample)
        trials.append((file.parent.name,sample))
    if len(trials)!=8:
        raise ValueError('Expected the eight recorded T4C hunts')
    save(OUT/f'trace_checks{suffix}.csv',checks)
    save(OUT/f'trace_trials{suffix}.csv',[dict(trial=n,**{k:c[k] for k in counts}) for n,c in trials])
    print(json.dumps(counts,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tilt30',action='store_true',help='Offline sensitivity check only')
    if parser.parse_args().tilt30:
        def tilt(level,reason,p):
            tag = suspect(level,reason,p)
            return None if tag=='down' and p.pitch<30 else tag
        with patch('mc_rl.depth_gate.suspect',tilt):
            replay('_tilt30')
    else:
        replay('')
