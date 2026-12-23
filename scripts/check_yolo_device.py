"""Compare decoded CPU and CUDA boxes and wall time on the same local replay images."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.day_vision import DayVision


def frames(name):
    nav = ROOT/'runs/route4/nav'
    if name=='prey':
        folders = sorted((nav/'graded_v1').glob('*_[1-6]_N2'))
        paths = [p/f'{t}.png' for p in folders if p.name.split('_')[0] in
                 ('cow','chicken','sheep','pig') for t in (0,8,16,24)]
    else:
        paths = [p for folder in sorted((nav/'day_v1').glob('*/'))
                 for p in sorted(folder.glob('*.png'),key=lambda f:int(f.stem))[:32]]
    return [np.array(Image.open(p).convert('RGB')) for p in paths if p.is_file()]


def check(name, threshold):
    images = frames(name)
    if not images:
        raise FileNotFoundError('Need the local day_v1 and graded_v1 replays')
    boxes = {}
    for device in ('cpu','cuda'):
        model = DayVision(ROOT/'weights'/f'{name}.torchscript',device=device)
        for i in range(8):
            model.candidates(images[i%len(images)],threshold)
        times, boxes[device] = [], []
        for image in images:
            start = perf_counter()
            boxes[device].append(model.candidates(image,threshold))
            times.append((perf_counter()-start)*1000)
        print(name,device,len(images),'images, median/p95 ms',np.percentile(times,[50,95]).round(2))
    diffs, changed = [], []
    for idx,(a,b) in enumerate(zip(boxes['cpu'],boxes['cuda'])):
        if len(a) != len(b):
            changed.append((idx,len(a),len(b)))
        elif a:
            diffs.extend(np.abs(np.array(a)-b))
    if not diffs:
        raise ValueError('Need non-empty detections for parity')
    maximum = np.max(diffs,axis=0)
    print(name,len(diffs),'paired boxes; changes in box count',changed,
          'max xywh (px)',maximum[:4]*512,'max score change',maximum[4])
    return not changed and maximum[:4].max()*512 < 1 and maximum[4]<.01


if __name__=='__main__':
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name())
    if not all([check('prey', .16),check('trunk', .10)]):
        sys.exit('Inspect differences before using the accelerated model.')
