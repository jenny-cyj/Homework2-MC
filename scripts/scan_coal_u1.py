"""Rescore complete episodes on the listed seeds without using old predictions."""
import csv
import sys
from pathlib import Path
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mc_rl.coal_vision import detect
from mc_rl.mining import mineral_boxes
from mc_rl.unified_skills import visible_coal


def scan(path):
    with np.load(path) as archive:
        for i,(pov,tick) in enumerate(zip(archive['pov'],archive['ticks'])):
            yield (path.stem.split('_')[-2],path.name,i,int(tick),
                   visible_coal(pov,mineral_boxes),visible_coal(pov,detect))


if __name__=='__main__':
    cv2.setNumThreads(1)
    seeds=set(Path(sys.argv[2]).read_text(encoding='utf-8-sig').split())
    files=[p for p in sorted(Path(sys.argv[1]).glob('*.npz')) if p.stem.split('_')[-2] in seeds]
    assert {p.stem.split('_')[-2] for p in files}==seeds
    with open(sys.argv[3],'w',newline='') as out,ThreadPoolExecutor(2) as pool:
        writer=csv.writer(out)
        writer.writerow(['seed','source','frame','tick','u1','candidate'])
        for rows in pool.map(lambda p:list(scan(p)),files):
            writer.writerows(rows)
            out.flush()
