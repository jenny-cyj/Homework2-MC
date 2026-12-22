"""Single-class Minecraft prey detector. Keep the wood checkpoint separate."""
import hashlib
import json
import shutil

from sample_animals import ROOT, OUT
from train_trunk_yolo import OUT as WOOD, read_boxes, to_yolo


def prepare():
    maps = {}
    for split in ('train', 'val'):
        records = json.loads((OUT/split/'index.json').read_text())
        expected = json.loads((ROOT/'annotations'/f'animals_{split}_index.txt').read_text())
        if records != expected:
            raise ValueError('Image sources changed. Check annotations before training.')
        maps[split] = {name.split('_')[-2] for name, _ in records}
        boxes = read_boxes(ROOT/'annotations'/f'animals_{split}.txt')
        images, labels = [OUT/'data'/part/split for part in ('images','labels')]
        for folder in images, labels:
            folder.mkdir(parents=True,exist_ok=True)
        for i in range(len(records)):
            shutil.copyfile(OUT/split/f'{i}.png',images/f'{i}.png')
            (labels/f'{i}.txt').write_text(''.join(map(to_yolo,boxes.get(i,[]))))
        print(split,len(maps[split]),'maps',len(records),'frames',len(boxes),'positives',
              sum(map(len,boxes.values())),'boxes')
    assert maps['train'].isdisjoint(maps['val'])
    (OUT/'animals.yaml').write_text(f"path: {OUT/'data'}\ntrain: images/train\nval: images/val\nnames: [prey]\n")


def train():
    from ultralytics import YOLO, settings
    settings.update({'sync': False})
    weights = WOOD/'yolov8n.pt'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == (
        'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36')
    if (OUT/'prey_v1').exists():
        raise FileExistsError('Keep existing run separate.')
    YOLO(str(weights)).train(data=str(OUT/'animals.yaml'), project=str(OUT),name='prey_v1',
        pretrained=True,epochs=60,patience=0,imgsz=512,batch=16,nbs=16,device=0,workers=2,
        cache='ram',amp=False,optimizer='AdamW',lr0=.0015,lrf=.05,cos_lr=True,
        warmup_epochs=3,seed=812,mosaic=.65,close_mosaic=10,scale=.50,
        translate=.25,hsv_s=.3,hsv_v=.38,plots=False,val=True,verbose=False)


if __name__ == '__main__':
    prepare()
    train()
