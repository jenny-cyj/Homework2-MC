"""Fixed palette audit on entire untrained seed trajectories. No game-state inputs."""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from mc_rl.prey_pig import pig_boxes
from survive_day.constants import EVAL_SEEDS


def scan(root, palette, out):
    folder = root/'runs/teacher_v2/ready'
    excluded = set(EVAL_SEEDS) | set(range(327411,327416)) | {
        1547,1566,1654,1914,6108,6111,6232,6234,6238,6245,6246}
    names = sorted(row['file'] for row in json.loads((folder/'manifest.json').read_text())['files']
                   if int(row['file'].split('_')[-2]) not in excluded)
    first = {}
    for name in names:
        first.setdefault(name.split('_')[-2],name)
    table = np.load(palette,allow_pickle=False)
    cv2.setNumThreads(1)

    def process(name):
        seed = name.split('_')[-2]
        with np.load(folder/name,allow_pickle=False) as chunk:
            images = chunk['pov']
            ticks = chunk['ticks']
        result = []
        for i,rgb in enumerate(images):
            boxes = pig_boxes(rgb,table)
            result.append((seed,name,i,int(ticks[i]),int(first[seed]==name and i%8==0),
                           len(boxes),boxes))
        return result

    with out.open('w',newline='') as stream, ThreadPoolExecutor(max_workers=3) as pool:
        writer = csv.writer(stream)
        writer.writerow('seed file frame tick previous_sample count boxes'.split())
        for rows in pool.map(process,names):
            writer.writerows(rows)
            stream.flush()


if __name__=='__main__':
    scan(*map(Path,sys.argv[1:]))
