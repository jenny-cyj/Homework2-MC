"""Fit pig chroma on external video frames. Keep timestamped screenshots separate."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from mc_rl.prey_pig import pig_boxes
from scripts.prey_u1_eval import match


def samples(root):
    raw = (root / 'annotations_ext.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '77314ddfcca7cc7327d45dcdec95158902d639714ea7e15b221989d8200d0c5b':
        raise ValueError('Unexpected annotation revision')
    data = json.loads(raw)
    boxes = defaultdict(list)
    for a in data['annotations']:
        if a['category_id'] == 4:
            boxes[a['image_id']].append(a['bbox'])
    seen = {}
    for im in data['images']:
        name = im['file_name']
        path = root / 'mobs' / name
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (640, 640, 3)
        group = 'video' if name.startswith('frame_') else 'screens'
        if group == 'video' and 100000 <= int(path.stem[6:]) < 110000:
            group = 'night_check'
        key = hashlib.sha256(rgb).digest()
        if key in seen:
            if seen[key] != group:
                raise ValueError('Duplicate across partitions')
            continue
        seen[key] = group
        gt = [('pig', (x+w/2)/640, (y+h/2)/640, w/640, h/640)
              for x,y,w,h in boxes[im['id']]]
        yield group, name, rgb, gt


def fit(rows, original):
    if original.shape != (2048,) or original.dtype != np.uint8:
        raise ValueError("Expected the original 2048-bin uint8 palette")
    positive = np.zeros((32,)*3, np.float64)
    negative = np.zeros_like(positive)
    votes = np.zeros_like(positive)
    for group, name, image, gt in rows:
        if group != 'video':
            continue
        pos = np.zeros(image.shape[:2], np.uint8)
        neg = np.ones_like(pos)
        for _,u,v,w,h in gt:
            x,y,X,Y = np.rint(np.array([u-w/4,v-h/4,u+w/4,v+h/4])*640).astype(int)
            pos[y:Y,x:X] = 1
            x,y,X,Y = np.rint(np.array([u-w/2,v-h/2,u+w/2,v+h/2])*640).astype(int)
            neg[y:Y,x:X] = 0
        def hist(mask):
            return cv2.calcHist([image],[0,1,2],mask,[32]*3,[0,256]*3)
        counts = hist(pos)
        votes += counts >= 4
        positive += counts
        negative += hist(neg)
    r,g,b = np.indices(positive.shape)
    pink = (r >= 4) & (r-g >= 2) & (r>=b) & (b>=g-3) & (2*g>=r-1)
    accepted = pink & ((votes>=2) | ((b>g+1)&(positive>40))) & (positive>negative*.005)
    return np.concatenate([original,accepted.ravel().astype(np.uint8)])


def evaluate(items, tables):
    results = defaultdict(Counter)
    for group, rgb, gt in items:
        r = results[group]
        r.update(frames=1, targets=len(gt))
        for label, table in tables.items():
            boxes = pig_boxes(rgb, table)
            hits = len(gt)-len(match(boxes,gt))
            r[label+'_hit'] += hits
            r[label+'_unmatched'] += len(boxes)-hits
    for group in sorted(results):
        print(group, dict(results[group]))


def external(rows):
    for group, _, im, gt in rows:
        sizes = [512,128] if gt else [512]
        for size in sizes:
            rgb = np.zeros((512,512,3),np.uint8)
            rgb[:size,:size] = cv2.resize(im, (size,size), interpolation=cv2.INTER_AREA)
            scaled = [('pig', *(z*size/512 for z in b[1:])) for b in gt]
            yield group+str(size),rgb,scaled


def local(root):
    from scripts.eval_pig_maps import test_frames
    for group, _, rgb, gt in test_frames(root):
        yield group, rgb, [b for b in gt if b[0]=='pig']


if __name__ == '__main__':
    root, base, output, local_root = map(Path, sys.argv[1:])
    old = np.load(base, allow_pickle=False)
    new = fit(samples(root), old)
    print('bins', old.sum(), new.sum())
    np.save(output,new,allow_pickle=False)
    tables = dict(old=old,new=new)
    evaluate(external(samples(root)),tables)
    evaluate(local(local_root),tables)
