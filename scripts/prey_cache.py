"""Cache training predictions separately from evaluation."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from mc_rl.day_vision import DayVision


def read(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB').resize((512,512), Image.Resampling.BILINEAR))


def training(root):
    base = root/'runs/route4/p0/taxonomy_experiment/data_taxonomy'
    for path in sorted((base/'images/train').glob('*.png')):
        rows = (base/'labels/train'/path.with_suffix('.txt').name).read_text().splitlines()
        yield path, [list(map(float,r.split())) for r in rows]


def cache(root,out):
    torch.set_num_threads(4)
    model = DayVision(root/'weights/prey.torchscript','cpu')
    with out.open('w') as stream:
        for path,gt in training(root):
            boxes = model.candidates(read(path),.10)
            print(json.dumps([path.name,gt,boxes]),file=stream,flush=True)


if __name__ == '__main__':
    cache(*map(Path,sys.argv[1:]))
