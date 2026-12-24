"""Audit matched decisions and summarize latency and peak process memory."""
import csv
import json
from pathlib import Path
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'runs/route4/nav'


def report(dest):
    def read(name):
        with (dest/name).open() as f:
            return list(csv.DictReader(f))
    frames = read('frames.csv')
    memory = read('gpu.csv')
    base = {}
    output = []
    for gpu in memory:
        arm,run = gpu['arm'],gpu['run']
        group = [r for r in frames if (r['arm'],r['run'])==(arm,run)]
        clip = {(r['lane'],r['t']):r for r in group}
        if not base:
            base = clip
        if len(clip)!=len(group) or clip.keys()!=base.keys():
            raise ValueError('Mismatched or duplicate frames')
        diff = []
        for key,r in clip.items():
            ref = base[key]
            diff.append(max(abs(a-b) for a,b in zip(json.loads(r['camera']),json.loads(ref['camera']))))
        lat = np.array([float(r['total']) for r in group])
        result = dict(run=run,arm=arm,frames=len(group),match=sum(int(r['match']) for r in group),
                      camera_max_delta_deg=max(diff),mean_ms=lat.mean(),p50_ms=np.median(lat),
                      p95_ms=np.percentile(lat,95),within_100ms_pct=100*(lat<=100).mean(),
                      allocated_mib=float(gpu['allocated_mib']),reserved_mib=float(gpu['reserved_mib']))
        output.append({k:round(float(v),4) if k not in ('run','arm') else v for k,v in result.items()})
    if len(frames)!=sum(r['frames'] for r in output):
        raise ValueError('Unaccounted rows')
    with (dest/'rounds.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for r in read('summary.csv'):
        peak = max(x['allocated_mib'] for x in output if x['arm']==r['arm'])
        print(r['arm'],r['match'],'/',r['n'],'p50',r['total_p50'],'p95',r['total_p95'],'peak MiB',peak)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='t4_perf')
    report(ROOT/parser.parse_args().out)
