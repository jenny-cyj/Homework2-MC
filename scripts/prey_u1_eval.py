"""Replay local B datasets through DayVision. Run python -m scripts.prey_u1_eval ROOT OUT."""
import csv
import hashlib
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from PIL import Image
from mc_rl.day_vision import DayVision
from mc_rl.hunter import choose_prey


def frames(root):
    p = root/'runs/route4/p0'
    frozen = p/'frozen_holdout'
    with (frozen/'holdout_labels.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['status'] == 'ok':
                yield 'frozen', frozen/'images'/(row['frame_id']+'.png'), [
                    ('animal', *map(float, box.split(','))) for box in row['boxes'].split(';') if box]
    for group, base, split in [
        ('val', p/'taxonomy_experiment/data_taxonomy', 'val'),

        ('mushroom', root/'prey_mushroom_B', 'train')]:
        for file in sorted((base/'images'/split).glob('*.png')):
            boxes = []
            for line in (base/'labels'/split/(file.stem+'.txt')).read_text().splitlines():
                cls, *xywh = line.split()
                name = {'0':'chicken','1':'cow','2':'pig','3':'sheep'}[cls] if group == 'val' else 'animal'
                boxes.append((name, *map(float, xywh)))
            yield group, file, boxes
    # Review of the near black sheep only. Other animals are not negatives.
    with Path(__file__).with_name('sheep1650_visible.csv').open() as stream:
        for row in list(csv.reader(stream))[1:]:
            tick,x,y,X,Y = map(int,row)
            yield 'sheep1650', root/f'black_sheep_1650_B/images/H3_1650_{tick:03d}.png', [
                ('black_sheep',(x+X)/1024,(y+Y)/1024,(X-x)/512,(Y-y)/512)]
    yield 'wall', Path(__file__).resolve().parents[1]/'figures/u1/wall.png', []


def iou(a,b):
    x,y,w,h = a[:4]
    X,Y,W,H = b[:4]
    area = max(0,min(x+w/2,X+W/2)-max(x-w/2,X-W/2))*max(0,min(y+h/2,Y+H/2)-max(y-h/2,Y-H/2))
    return area/(w*h+W*H-area)


def match(pred, gt):
    left = set(range(len(gt)))
    for box in sorted(pred,key=lambda b:-b[4]):
        if left:
            overlap, i = max((iou(box,gt[j][1:]),j) for j in left)
            if overlap >= .5:
                left.remove(i)
    return left


def run(root,out):
    torch.set_num_threads(4)
    data = list(frames(root))
    print(Counter(g for g,_,_ in data))
    with out.open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow('model group frame stage gt pred tp fp missed ms boxes'.split())
        for name in ['prey','prey_mushroom','boost_long']:
            path = root/'weights'/(name+'.torchscript')
            if name == "boost_long":
                path = root/"runs/route4/p0/black_sheep_experiment/boost_long.torchscript"
            print(name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
            detect = DayVision(path,'cpu')
            for _ in range(8):
                detect.candidates(np.zeros((512,512,3),np.uint8),.30)
            for group,path,gt in data:
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR))
                start = time.perf_counter()
                raw = detect.candidates(rgb,.30)
                ms = (time.perf_counter()-start)*1000
                eligible = [b for b in raw if choose_prey([b],0,None) is not None]
                for stage, boxes in [('raw',raw),('eligible',eligible)]:
                    missed = match(boxes,gt)
                    tp = len(gt)-len(missed)
                    writer.writerow([name,group,path.name,stage,','.join(b[0] for b in gt),
                                     len(boxes),tp,'' if group == 'sheep1650' else len(boxes)-tp,','.join(gt[i][0] for i in sorted(missed)),
                                     round(ms,3),boxes])
            stream.flush()


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
