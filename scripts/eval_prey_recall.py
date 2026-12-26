"""Compare U1 acquisition variants on the same RGB frames, with one YOLO pass."""
import csv
import sys
import time
from pathlib import Path
from collections import defaultdict
from math import sqrt

import numpy as np
import torch
from mc_rl.day_vision import DayVision
from mc_rl.prey_verify import VerifiedPrey, RecallPrey
from mc_rl.prey_guard import GuardedPrey
from mc_rl.hunter import choose_prey
from scripts.prey_cache import read
from scripts.prey_u1_eval import frames, match


class Cached:
    def candidates(self, pov, threshold):
        return [b for b in self.boxes if b[4] > threshold]


def run(root,weights,out):
    torch.set_num_threads(4)
    model = DayVision(root/'weights/prey.torchscript','cpu')
    cache = Cached()
    variants = dict(guard=GuardedPrey(cache), verify=VerifiedPrey(cache,weights),
                    recall=RecallPrey(cache,weights))
    for _ in range(8):
        model.candidates(np.zeros((512,512,3),np.uint8),.15)
    totals = defaultdict(lambda:np.zeros(6,int))
    with out.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('group frame variant gt tp fp small_gt small_tp selected_hit missed raw candidates detector_ms filter_ms'.split())
        for group,path,gt in frames(root):
            rgb = read(path)
            start = time.perf_counter()
            cache.boxes = model.candidates(rgb,.15)
            det = (time.perf_counter()-start)*1000
            small = {i for i,b in enumerate(gt) if sqrt(b[3]*b[4])*512 < 32}
            for stage,detector in variants.items():
                start = time.perf_counter()
                boxes = [b for b in detector.candidates(rgb,.30) if choose_prey([b],0,None)]
                ms = (time.perf_counter()-start)*1000
                selected = choose_prey(boxes,0,None)
                hit = int(selected is not None and len(match([selected],gt)) < len(gt))
                missed = match(boxes,gt)
                tp = len(gt)-len(missed)
                fp = None if group=='sheep1650' else len(boxes)-tp
                counts = [len(gt),tp,fp,len(small),len(small-missed),hit]
                totals[group,stage] += [v or 0 for v in counts]
                writer.writerow([group,path.name,stage,*counts,[gt[i][0] for i in sorted(missed)],
                                 cache.boxes,boxes,round(det,3),round(ms,3)])
    for key,counts in totals.items():
        print(key,counts)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
