"""Compare the deployed trunk CNN and the frozen YOLOv8n on identical RGB frames."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import os

# Keep this CPU-only benchmark out of the WSL CUDA runtime.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

from train_trunk_yolo import D, OUT, ROOT, read_boxes

import cv2
import numpy as np
import torch

sys.path.insert(0, str(ROOT))
from mc_rl.woodland import Woodland
from mc_rl.yolo_trunk import YoloTrunk, select_trunk

SITE = OUT / 'compare'
YOLO_PATH = OUT / 'finetune/weights/last.pt'
CNN_PATH = D / 'trunk.pt'


def verdict(target, boxes, size, margin):
    if target is None:
        return 'miss' if boxes else 'negative'
    if not boxes:
        return 'false'
    x, y = [int(v * size) for v in target[:2]]
    for l, t, r, b in boxes:
        if l-margin <= x <= r+margin and t-margin <= y <= b+margin:
            return 'hit'
    return 'wrong'


def summarize(labels):
    c = Counter(labels)
    positive = c['hit'] + c['miss'] + c['wrong']
    negative = c['false'] + c['negative']
    return dict(counts=dict(c), positive=positive, negative=negative,
                hit_rate=c['hit']/positive, false_rate=c['false']/negative)


def bench(detect, frames):
    for frame in frames[:8]:
        detect(frame)
    torch.set_num_threads(1)
    times = []
    for _ in range(3):
        for frame in frames:
            start = perf_counter_ns()
            detect(frame)
            times.append((perf_counter_ns() - start)/1e6)
    return dict(median_ms=float(np.median(times)), p90_ms=float(np.percentile(times,90)),
                count=len(times), threads=torch.get_num_threads())


def load_set(split):
    if split == 'val':
        base = OUT / 'data/images/val'
        boxes = read_boxes(D/'validation.txt')
        index = json.loads((D/'val_index.json').read_text())
        source = [f"{name} · {t}" for name, t in index]
        size, margin = 144, 4
    else:
        base = OUT/'field'
        boxes = read_boxes(ROOT/'annotations/wood_eval_boxes216.txt')
        index = json.loads((base/'index.json').read_text())
        with (ROOT/'annotations/wood_eval_frames.csv').open() as stream:
            expected = list(csv.DictReader(stream))
        for i, r in enumerate(expected):
            if hashlib.sha256((base / f'{i:03}.png').read_bytes()).hexdigest() != r['sha256']:
                raise ValueError('Frame mismatch, do not use the existing annotations.')
        source = [f"{r['seed']} · {r['ticks']:g} 刻" for r in index]
        size, margin = 216, 6
    assert len(index) == 60
    for i, src in enumerate(source):
        bgr = cv2.imread(str(base / f'{i:03}.png'))
        assert bgr.shape == (512, 512, 3)
        file = f'{split}_{i:03}.jpg'
        assert cv2.imwrite(str(SITE/file), bgr)
        yield np.ascontiguousarray(bgr[:, :, ::-1]), dict(
            split=split, i=i, src=src, file=file, size=size, margin=margin, boxes=boxes.get(i, []))


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    SITE.mkdir(exist_ok=True)
    cnn = Woodland(CNN_PATH, 'wood')
    yolo = YoloTrunk(YOLO_PATH)
    summary = dict(sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                           for f in [CNN_PATH, YOLO_PATH, OUT/'yolov8n.pt', ROOT/'annotations/wood_eval_boxes216.txt']})
    results, frames = [], []
    for split in ['val','field']:
        rows = []
        for pov, item in load_set(split):
            frames.append(pov)
            candidates = yolo.candidates(pov, .05)
            item['candidates'] = candidates
            for label, target in [('cnn',cnn.detect(pov)), ('yolo',select_trunk(candidates))]:
                item[label] = target
                item[label+'_result'] = verdict(target, item['boxes'], item['size'], item['margin'])
                item[label+'_strict'] = verdict(target, item['boxes'], item['size'], 0)
            rows.append(item)
        results.extend(rows)
        summary[split] = {key:summarize([r[key] for r in rows]) for key in
                          ('cnn_result','yolo_result','cnn_strict','yolo_strict')}
        summary[split]['thresholds'] = {str(t): summarize([
            verdict(select_trunk(r['candidates'], t), r['boxes'], r['size'], r['margin'])
            for r in rows]) for t in (.1,.25,.4,.5,.65)}
        for key in ('cnn_result','yolo_result'):
            print(split,key,summary[split][key], flush=True)
    assert summary['val']['cnn_result']['counts']==dict(hit=29,miss=7,negative=14,wrong=1,false=9)
    (SITE/'predictions.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (SITE/'metrics.json').write_text(json.dumps(summary, indent=2))
    # Warmed single-frame inference, excluding file access, including target selection.
    summary['cpu'] = {'cnn':bench(cnn.detect, frames), 'yolo':bench(yolo.detect, frames)}
    print(summary['cpu'])
    (SITE/'metrics.json').write_text(json.dumps(summary, indent=2))
    template = Path(__file__).with_name('trunk_comparison.html').read_text()
    (SITE/'index.html').write_text(template.replace('/*METRICS*/',json.dumps(summary)).replace(
        '/*DATA*/', json.dumps(results, ensure_ascii=False)))


if __name__ == '__main__':
    main()
