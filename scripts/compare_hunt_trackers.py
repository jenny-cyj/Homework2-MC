"""Replay fixed camera trajectories. No reward or subsequent live actions inferred."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import json
from statistics import median
import time

from scripts.cache_hunt_detections import CACHE, check, fingerprint, read, rgb, trials
from mc_rl.focus import FocusPrey
from mc_rl.visual_tracking import BotPrey, MaskPrey
from scripts.report_hunt_series import write_csv


class Cached:
    def candidates(self, pov, threshold):
        return self.boxes


def probes(rows):
    # First missing decision on each recorded lock that eventually times out.
    last = None
    for i,r in enumerate(rows):
        if 'search_expired' in r['events'] and last is not None:
            yield last+1
            last = None
        if r['target'] and r['lock'] is not None:
            last = i


def replay(folder,rows):
    cache = read(CACHE/(folder.name+'.json'))
    check(cache['digest']==fingerprint(folder) and len(cache['boxes'])==len(rows),folder)
    sample = set(probes(rows))
    detector = Cached()
    agents = dict(T1=FocusPrey(detector),T3=BotPrey(detector),T4=MaskPrey(detector))
    for a in agents.values():
        a.strike = -100
    for i,(row,boxes) in enumerate(zip(rows,cache['boxes'])):
        t = row['t']
        pov = rgb(folder,t)
        detector.boxes = boxes
        state = dict(row,ticks=t)
        entry = dict(trial=folder.name,t=t,probe=i in sample,boxes=len(boxes))
        for variant,a in agents.items():
            a.state = state
            init = a.last is None or t-a.last[0]>24
            start = time.perf_counter()
            b = a.candidates(pov,.16)
            ms = (time.perf_counter()-start)*1000
            entry[variant] = b[0] if b else None
            entry[variant+'_init'] = bool(init and b)
            entry[variant+'_ms'] = round(ms,3)
            entry[variant+'_method'] = a.event['method']
            if row['macro']=='attack':
                a.strike = t
        yield entry


def summary(traces):
    rows = []
    for name in ('T1','T3','T4'):
        active = [r for r in traces if r[name] and not r[name+'_init']]
        sample = [r for r in traces if r['probe']]
        rows.append(dict(version=name,frames=len(traces),output=sum(bool(r[name]) for r in traces),
            starts=sum(r[name+'_init'] for r in traces),probes=len(sample),
            probe_continue=sum(bool(r[name]) and not r[name+'_init'] for r in sample),
            probe_output=sum(bool(r[name]) for r in sample),
            median_update_ms=round(median(r[name+'_ms'] for r in active),2)))
    write_csv(CACHE/'summary.csv',rows)
    for r in rows:
        print(r)


if __name__=='__main__':
    import torch,cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    all_rows = []
    for folder,rows in trials():
        print(folder.name,len(rows),time.strftime('%T'),flush=True)
        path = CACHE/(folder.name+'.tracks.json')
        results = list(replay(folder,rows))
        path.write_text(json.dumps(results))
        all_rows.extend(results)
    write_csv(CACHE/'probes.csv',[r for r in all_rows if r['probe']])
    summary(all_rows)
