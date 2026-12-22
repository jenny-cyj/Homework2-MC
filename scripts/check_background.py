"""Check historical false positives and labeled animals separately, without changing trials."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.prey_background import BackgroundGuard, background_reason

OUT = ROOT/'runs/route4/aim'
DATA = ROOT/'runs/route4/hunt/data'


def label_checks(split):
    labels = DATA/'labels'/split
    assert labels.is_dir(),labels
    for path in sorted(labels.glob('*.txt')):
        image = np.asarray(Image.open(DATA/'images'/split/(path.stem+'.png')).convert('RGB'))
        for i,line in enumerate(path.read_text().splitlines()):
            box = list(map(float,line.split()[1:]))
            yield dict(group=split,frame=path.stem,index=i,review='animal',
                       rejected=background_reason(image,box))


def reviewed(episode,t):
    # Offline human review only. Neither seeds nor event timestamps enter the guard.
    if episode=='H2M_193703':
        if t in (792,3506):
            return 'other_background'
        if t in (2264,2266,2268,2342,2348,2350):
            return 'sun'
        return 'brown_mushroom'
    if episode=='H1_193702' and t in (3104,3108):
        return 'yellow_flower'
    if episode=='H0_193703' and t==1216:
        return 'sun'
    return 'unlabeled'


def logged(path):
    episode = path.parent.name+'_'+path.stem.split('_')[-1]
    for d in json.loads(path.read_text()):
        if not d['target']:
            continue
        t = d['tick']
        frame = OUT/'frames'/episode/f'{t}.png'
        if not frame.exists():
            if path.parent.name in ('H3','H2M'):
                raise FileNotFoundError(frame)
            continue
        image = np.asarray(Image.open(frame).convert('RGB'))
        yield dict(group=episode,frame=t,index=0,review=reviewed(episode,t),
                   rejected=background_reason(image,d['target']))


def redetect():
    import torch
    from mc_rl.day_vision import DayVision
    from mc_rl.hunter import choose_prey
    from mc_rl.prey_guard import GuardedPrey

    class RecordedCandidates:
        def candidates(self,pov,threshold):
            self.boxes = detector.candidates(pov,threshold)
            return self.boxes

    torch.set_num_threads(1)
    detector = GuardedPrey(DayVision(ROOT/'weights/prey.torchscript'))
    raw = RecordedCandidates()
    guarded = BackgroundGuard(raw)
    episode = 'H2M_193703'
    actions = json.loads((OUT/'H2M/prefix_193703.states').read_text())
    examples = [(r['tick'],OUT/'frames'/episode/(str(r['tick'])+'.png'),r['target'])
                for r in actions if r['target']]
    results = []
    for source,items in ((episode,examples),
                         ('val',[(p.stem,p,None) for p in sorted((DATA/'images/val').glob('*.png'))])):
        part = []
        for t,path,recorded in items:
            image = np.asarray(Image.open(path).convert('RGB'))
            filtered = guarded.candidates(image,.16)
            if recorded:
                assert any(np.allclose(b,recorded[:5],atol=1e-5) for b in raw.boxes)
            # Existence of an eligible box is independent of yaw. Test both thresholds.
            row = dict(source=source,frame=t,before=len(raw.boxes),after=len(filtered))
            for label,boxes in [('base',raw.boxes),('guard',filtered)]:
                row[label+'_fresh'] = int(choose_prey(boxes,0.,None) is not None)
                row[label+'_continue'] = int(choose_prey(boxes,0.,0.) is not None)
            part.append(row)
        print(source,len(part),{k:sum(r[k] for r in part) for k in list(part[0])[2:]})
        results.extend(part)
    with (OUT/'background_detections.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--redetect',action='store_true',help='rerun YOLO on 66 failure and 60 validation frames')
    if parser.parse_args().redetect:
        return redetect()
    rows = []
    for split in ('train','val'):
        rows.extend(label_checks(split))
    for path in sorted(OUT.glob('H*/prefix_*.states')):
        if path.with_suffix('.json').exists():
            rows.extend(logged(path))
    for group in sorted(set(r['group'] for r in rows)):
        part = [r for r in rows if r['group']==group]
        print(group,len(part),Counter(r['rejected'] or 'keep' for r in part))
    with (OUT/'background.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
