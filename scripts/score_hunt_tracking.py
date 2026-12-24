"""Score annotated failure frames and short herd clips separately from live rewards."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.cache_hunt_detections import CACHE, read, rgb, fingerprint, WEIGHT
from scripts.compare_hunt_trackers import replay
from scripts.report_hunt_series import write_csv
from mc_rl.visual_tracking import iou

ARMS = ('T1','T3','T4')


def losses():
    with (ROOT/'annotations/route4_track_losses.csv').open() as f:
        for label in csv.DictReader(f):
            t = int(label['t'])
            rows = read(CACHE/(label['trial']+'.tracks.json'))
            index = next(i for i,r in enumerate(rows) if r['t']==t)
            row = rows[index]
            if not row['probe']:
                raise ValueError(label)
            result = dict(label)
            for arm in ARMS:
                box = row[arm]
                result[arm] = 'empty'
                if box:
                    result[arm] = 'off'
                    if label['status']=='visible':
                        x,y,X,Y = [float(label[k]) for k in ('left','top','right','bottom')]
                        truth = [(x+X)/2,(y+Y)/2,X-x,Y-y]
                        overlap = iou(box,truth)
                        if overlap>=.3:
                            result[arm] = 'new' if row[arm+'_init'] else 'continued'
                if label['status']=='uncertain':
                    result[arm] = 'exclude'
            yield result


# Manually marked target centres on 168x168 review grid. The
# checkpoints include a moving target alongside another animal.
HERDS = [
    ('handoff_h51_new/294005',0,[(8,74,103),(16,70,109),(24,63,101),(32,58,96)]),
    ('handoff_h5/193804',8,[(16,60,90),(24,71,88),(32,79,95),(40,82,98),(48,80,97)]),
    ('handoff_h5/6121',16,[(24,91,85),(32,109,100),(40,129,81),(48,134,80),(56,129,78)]),
]


def herd():
    import json,torch,cv2
    from mc_rl.day_vision import DayVision
    from mc_rl.prey_guard import GuardedPrey
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    detector = GuardedPrey(DayVision(WEIGHT,device='cpu'))
    for location,start,marks in HERDS:
        folder = CACHE.parent.parent/'aim'/location
        rows = [r for r in read(folder/'result.json')['rows'] if start<=r['t']<=marks[-1][0]]
        # Initialise all methods from the same target already selected in the
        # source episode. Score later frames independently of recorded locks.
        boxes = [detector.candidates(rgb(folder,r['t']),.16) for r in rows]
        boxes[0] = [rows[0]['target'][:5]]
        (CACHE/(folder.name+'.json')).write_text(json.dumps(dict(digest=fingerprint(folder),boxes=boxes)))
        result = list(replay(folder,rows))
        (CACHE/(folder.name+'.tracks.json')).write_text(json.dumps(result))
        for t,x,y in marks:
            frame = next(r for r in result if r['t']==t)
            record = dict(trial=folder.name,t=t,x=x/168,y=y/168)
            for arm in ARMS:
                box = frame[arm]
                if not box:
                    record[arm] = 'empty'
                elif abs(box[0]-x/168)<=box[2]/2+.012 and abs(box[1]-y/168)<=box[3]/2+.012:
                    record[arm] = 'new' if frame[arm+'_init'] else 'on'
                else:
                    record[arm] = 'off'
            yield record


if __name__=='__main__':
    from collections import Counter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--herd',action='store_true')
    args = p.parse_args()
    data = list(herd() if args.herd else losses())
    write_csv(CACHE/('herd.csv' if args.herd else 'losses.csv'),data)
    for arm in ARMS:
        for group in sorted({d.get('status','herd') for d in data}):
            print(arm,group,Counter(d[arm] for d in data if d.get('status','herd')==group))
