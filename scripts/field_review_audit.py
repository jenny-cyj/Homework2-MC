"""Replay paired B field images. Unreviewed areas are unknown, never negatives."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from mc_rl.field_review import prey_proposals, review_prey
from mc_rl.wool_review import pale_compact, wool_overlap


def pixels(box):
    x, y, w, h = box[:4]
    return [512*(x-w/2), 512*(y-h/2), 512*(x+w/2), 512*(y+h/2)]


def iou(a, b):
    if not b:
        return 0.
    l, t, r, u = a
    x, y, z, w = b
    inter = max(0, min(r, z)-max(l, x)) * max(0, min(u, w)-max(t, y))
    return inter / max(1., (r-l)*(u-t)+(z-x)*(w-y)-inter)


def metrics(row, boxes):
    """One reference target per frame at most. Negative regions are explicit."""
    gt = row['box']
    hits, false_boxes = [], []
    for i, box in enumerate(boxes):
        if iou(pixels(box), gt) >= .30:
            hits.append(i)
        elif any(l <= box[0]*512 < r and t <= box[1]*512 < b
                 for l, t, r, b in row['negative_regions']):
            false_boxes.append(i)
    return dict(annotated_targets=int(bool(gt)), detected_targets=int(bool(hits)),
                top1_correct=int(0 in hits), false_positive_boxes=len(false_boxes),
                reviewed_frames=1, false_positive_frames=int(bool(false_boxes)))


def evaluate(row, rgb, proposals, trees):
    before = review_prey(rgb, proposals, baseline=True)
    after = review_prey(rgb, proposals)
    old = [d.proposal.box for d in before if d.keep]
    new = [d.proposal.box for d in after if d.keep]
    details = dict(prey_before=before, prey_after=after)
    if row['role'] == 'wood':
        old, new_prey, new = [], new, []
        details['trees'] = []
        for box in sorted(trees, key=lambda b: -b[4]):
            pale = pale_compact(rgb, box)
            wool = wool_overlap(rgb, box, new_prey)
            details['trees'].append(dict(box=box, pale=pale, wool=wool))
            if not pale:
                old.append(box)
                if not wool:
                    new.append(box)
    return dict(row, **details, before=old, after=new,
                metrics={k: metrics(row, v) for k, v in [('before', old), ('after', new)]})


def report(rows, out, version):
    counts = defaultdict(lambda: defaultdict(int))
    with (out / 'predictions.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            print(json.dumps(row, default=float), file=f)
            for arm, values in row['metrics'].items():
                key = row['seed'], row['role'], row['category'], arm
                for field, value in values.items():
                    counts[key][field] += value
    with (out / 'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'commit', 'seed', 'task', 'slice',
                         *next(iter(counts.values())), 'notes'])
        for (seed, role, category, arm), totals in sorted(counts.items()):
            note = 'IoU>=0.30; top1 global; FP only in annotated negative regions'
            if role == 'wood':
                note += '; trunk YOLO + P6 pale filter, no oak rules'
            writer.writerow([arm, version, seed, role, category, *totals.values(), note])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--commit', default='local')
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    import torch
    from mc_rl.day_vision import DayVision
    from mc_rl.prey_verify import VerifiedPrey
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    prey = DayVision(args.weights / 'prey.torchscript', device='cpu')
    verifier = VerifiedPrey(prey, args.weights / 'prey_verify.npz')
    wood = DayVision(args.weights / 'trunk.torchscript', device='cpu')
    labels = json.loads((args.data / 'labels.json').read_text(encoding='utf-8'))
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for row in labels:
        data = (args.data / 'images' / (row['name'] + '.png')).read_bytes()
        if sha256(data).hexdigest() != row['sha256']:
            raise ValueError('Mismatched image: ' + row['name'])
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), 1), cv2.COLOR_BGR2RGB)
        proposals = prey_proposals(rgb, prey, verifier)
        trees = wood.candidates(rgb, .155) if row['role'] == 'wood' else ()
        results.append(evaluate(row, rgb, proposals, trees))
    report(results, args.out, args.commit)


if __name__ == '__main__':
    main()
