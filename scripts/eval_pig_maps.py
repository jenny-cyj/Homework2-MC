"""Matched-frame pig recall. New maps are colour-screened diagnostics only."""
from pathlib import Path
import csv,sys,time
import numpy as np
import torch
from mc_rl.day_vision import DayVision
from mc_rl.prey_surface import TerrainAwarePrey
from mc_rl.prey_pig import PigPrey
from scripts.eval_prey_recall import Cached
from scripts.prey_u1_eval import frames,match
from scripts.prey_cache import read
from scripts.report_prey_review import labels


def test_frames(root):
    last = None
    with Path(__file__).with_name('pig_maps.csv').open() as f:
        for row in csv.DictReader(f):
            name = row['file']
            if name != last:
                with np.load(root/'runs/teacher_v2/ready'/name) as d:
                    imgs = d['pov']
                last = name
            gt = []
            for coords in row['visible_xyxy_512'].split(';'):
                if coords:
                    x,y,X,Y = map(int,coords.split())
                    gt.append(('pig',(x+X)/1024,(y+Y)/1024,(X-x)/512,(Y-y)/512))
            i = int(row['frame'])
            yield ('stride_' if i%8==0 else 'screen_')+name.split('_')[-2],name+'#'+str(i),imgs[i],gt
    for name,gt in labels().items():
        if '6246' in name:
            yield 'regression_6246',name,read(root/'runs/route4/p0/domain_expansion/images'/name),gt
    for g,p,gt in frames(root):
        yield g,p.name,read(p),gt


def run(root,weights,palette,out):
    torch.set_num_threads(4)
    model = DayVision(root/'weights/prey.torchscript','cpu')
    cache = Cached()
    base = TerrainAwarePrey(cache,weights)
    pig = PigPrey(cache,weights,palette)
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        write = csv.writer(f).writerow
        write('group frame gt before after added unmatched_added ms_before ms_after new_boxes missed_at_most_20'.split())
        for group,name,rgb,gt in test_frames(root):
            cache.boxes = model.candidates(rgb,.15)
            start = time.perf_counter()
            a = base.candidates(rgb,.30)
            mid = time.perf_counter()
            b = pig.candidates(rgb,.30)
            end = time.perf_counter()
            assert b[:len(a)]==a
            m,n = match(a,gt),match(b,gt)
            write([group,name,len(gt),len(gt)-len(m),len(gt)-len(n),len(b)-len(a),
                   len(b)-len(a)-len(m)+len(n),round((mid-start)*1000,3),round((end-mid)*1000,3),
                   b[len(a):],sum(max(gt[i][3:])*512<=20 for i in n)])


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
