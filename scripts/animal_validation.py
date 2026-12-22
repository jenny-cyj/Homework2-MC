"""Recheck the selected detector at the threshold for starting a pursuit."""
import json
import os

# Use the same WSL CPU inference path as the game workers.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

import cv2

from sample_animals import OUT, ROOT
from train_trunk_yolo import read_boxes
from mc_rl.hunter import choose_prey
from mc_rl.yolo_trunk import YoloTrunk


def overlap(a, b):
    x, y, w, h = a
    u, v, r, s = b
    inter = max(0, min(x+w, u+r)-max(x, u)) * max(0, min(y+h, v+s)-max(y, v))
    return inter / (w*h + r*s - inter)


def check():
    model = YoloTrunk(OUT/'prey_v1/weights/best.pt')
    boxes = read_boxes(ROOT/'annotations/animals_val.txt')
    images = json.loads((OUT/'val/index.json').read_text())
    rows = []
    for i in range(len(images)):
        im = cv2.imread(str(OUT/'val'/f'{i}.png'))
        truth = [(x/144,y/144,(r-x+1)/144,(s-y+1)/144) for x,y,r,s in boxes.get(i,[])]
        found = model.candidates(im[:,:,::-1], .30)
        matched = set()
        predictions = []
        for box in sorted(found, key=lambda b: -b[-1]):
            if choose_prey([box], 0, None) is None:
                continue
            x,y,w,h,c = box
            rect = (x-w/2,y-h/2,w,h)
            iou, index = max(((overlap(rect, b),j) for j,b in enumerate(truth)
                             if j not in matched),default=(0,None))
            good = iou >= .50
            if good:
                matched.add(index)
            predictions.append(dict(xywh=box,iou=iou,matched=good))
        large = {j for j,b in enumerate(truth) if max(b[2:]) >= .2}
        rows.append(dict(frame=i, predictions=predictions, n=len(truth),tp=len(matched),
                         large=len(large), large_tp=len(matched & large)))
    counts = {k:sum(row[k] for row in rows) for k in ('tp','n','large','large_tp')}
    counts['detected'] = sum(len(row['predictions']) for row in rows)
    counts['background'] = sum(not row['n'] for row in rows)
    counts['false_background'] = sum(not row['n'] and bool(row['predictions']) for row in rows)
    print(counts)
    (OUT/'validation.json').write_text(json.dumps(dict(counts=counts,frames=rows),indent=2))


if __name__ == '__main__':
    check()
