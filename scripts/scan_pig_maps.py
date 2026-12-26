"""Scan one chunk per map, first file in lexical order, every eighth frame."""
import csv,json,sys
from pathlib import Path
import numpy as np
from mc_rl.prey_pig import pig_boxes
from survive_day.constants import EVAL_SEEDS


def scan(root,palette,out):
    folder = root/'runs/teacher_v2/ready'
    maps = {}
    excluded = set(EVAL_SEEDS)|set(range(327411,327416))|{1547,1566,1654,1914,6108,6111,6232,6234,6238,6245,6246}
    for row in json.loads((folder/'manifest.json').read_text())['files']:
        name = row['file']
        seed = int(name.split('_')[-2])
        if seed not in excluded:
            maps[seed] = min(name,maps.get(seed,name))
    table = np.load(palette,allow_pickle=False)
    with out.open('w',newline='') as f:
        write = csv.writer(f).writerow
        write('seed file frame proposals boxes'.split())
        for seed,name in sorted(maps.items()):
            with np.load(folder/name) as z:
                for i,rgb in enumerate(z['pov'][::8]):
                    boxes = pig_boxes(rgb,table)
                    write([seed,name,i*8,len(boxes),boxes])
            f.flush()


if __name__=='__main__':
    scan(*map(Path,sys.argv[1:]))
