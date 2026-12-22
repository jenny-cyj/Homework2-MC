"""Train a small detector with the exact frame indices used by the trunk CNN."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'runs/route4'
OUT = D / 'yolo_trial'
os.environ.setdefault('YOLO_CONFIG_DIR', str(OUT / 'config'))
os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')


def read_boxes(path):
    boxes = {}
    for line in path.read_text().splitlines():
        i, *values = map(int, line.split())
        assert i not in boxes
        boxes[i] = np.asarray(values).reshape(-1, 4).tolist()
    return boxes


def to_yolo(box):
    x, y, right, bottom = box
    assert 0 <= x <= right < 144 and 0 <= y <= bottom < 144
    # Original masks include the bottom row and the rightmost column.
    return f'0 {(x+right+1)/288} {(y+bottom+1)/288} {(right+1-x)/144} {(bottom+1-y)/144}\n'


def prepare():
    maps = {}
    for split, filename in [('train', 'boxes.txt'), ('val', 'validation.txt')]:
        dirs = [OUT / 'data' / kind / split for kind in ('images', 'labels')]
        for path in dirs:
            path.mkdir(parents=True, exist_ok=True)
        indices = json.loads((D / f'{split}_index.json').read_text())
        maps[split] = {name.split('_')[-2] for name, _ in indices}
        boxes = read_boxes(D / filename)
        reference = np.load(D / f'{split}.npy', mmap_mode='r')
        assert len(indices) == len(reference) and max(boxes) < len(indices)
        for name in sorted(set(idx[0] for idx in indices)):
            with np.load(D.parent / 'teacher_v2/ready' / name) as shard:
                frames = shard['pov']
            for i, (source, t) in enumerate(indices):
                if source != name:
                    continue
                frame = frames[t]
                assert frame.shape == (512, 512, 3)
                assert np.array_equal(cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA), reference[i])
                if not cv2.imwrite(str(dirs[0] / f'{i:03}.png'), frame[:, :, ::-1]):
                    raise IOError(name)
                (dirs[1] / f'{i:03}.txt').write_text(''.join(map(to_yolo, boxes.get(i, []))))
        print(split, len(indices), 'images', len(maps[split]), 'maps', len(boxes), 'positive frames')
    assert not maps['train'] & maps['val']
    (OUT / 'trunk.yaml').write_text(f"path: {OUT/'data'}\ntrain: images/train\nval: images/val\nnames: [trunk]\n")


def train(pretrained):
    from ultralytics import YOLO, settings
    settings.update({'sync': False})
    name = 'finetune' if pretrained else 'scratch'
    if (OUT / name).exists():
        raise FileExistsError('Move the prior experiment directory before retraining.')
    # Official Ultralytics assets release v8.3.0, yolov8n.pt.
    weights = OUT / 'yolov8n.pt'
    if pretrained and hashlib.sha256(weights.read_bytes()).hexdigest() != (
        'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
    ):
        raise ValueError('Unexpected base model digest')
    model = YOLO(str(weights) if pretrained else 'yolov8n.yaml')
    model.train(data=str(OUT / 'trunk.yaml'), project=str(OUT), name=name,
                pretrained=pretrained, epochs=100, patience=0, imgsz=512, batch=16, nbs=16,
                device=0, workers=2, cache='ram', amp=False, optimizer='AdamW',
                lr0=.002, lrf=.05, cos_lr=True, warmup_epochs=3, seed=811,
                mosaic=.55, close_mosaic=15, scale=.45, hsv_s=.35, hsv_v=.4,
                plots=False, val=False, verbose=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrained', action='store_true')
    parser.add_argument('--reuse-data', action='store_true')
    args = parser.parse_args()
    if not args.reuse_data:
        prepare()
    train(args.pretrained)
