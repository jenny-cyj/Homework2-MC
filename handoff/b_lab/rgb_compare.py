"""Re-score the same RGBs with focus off/on and compare with the JPEG preview.
Pass one or more --save-rgb archer/on folders recorded with low_light + focus.
"""
import argparse
import csv
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch
from low_light import LowLight


def best(boxes):
    return max((p for kind,p,b in boxes if kind=='skeleton' and b[3]>=.043),default=0.)


def score(model,path,focus):
    img=cv2.imread(str(path))
    if img is None or img.shape!=(512,512,3):raise ValueError(path.name)
    model.focus=focus
    p=best(model.hostiles(img[:,:,::-1].copy()))
    return p,model.extra[0][-1] if model.extra else ''


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('episodes',nargs='+',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with contextlib.redirect_stdout(sys.stderr):
        model=LowLight(args.checkpoint,with_wolf=False)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['suite','tick','png_sha256','logged','no_focus','focus','view','preview','preview_view'])
    for d in args.episodes:
        summary=json.loads((d/'summary.json').read_text())
        rows=[json.loads(x) for x in (d/'trace.jsonl').read_text().splitlines()]
        if len(rows)!=summary['ticks']:raise ValueError('Incomplete episode')
        scans=[r for r in rows if r['gate'].get('observed')]
        if not scans or len(scans)!=len(list((d/'rgb').glob('*.png'))):
            raise ValueError('One PNG per scheduled observation is required')
        for r in scans:
            t=r['t']
            path=d/'rgb'/f'{t:05}.png'
            recorded=best(r['gate']['detections'])
            raw,source=score(model,path,True)
            baseline=score(model,path,False)[0]
            jpeg,jview=score(model,d/f'{t:05}.jpg',True)
            out.writerow([d.parent.parent.name,t,hashlib.sha256(path.read_bytes()).hexdigest(),
                          recorded,baseline,raw,source,jpeg,jview])
            sys.stdout.flush()


if __name__=='__main__':
    main()
