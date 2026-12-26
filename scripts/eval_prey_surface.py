from pathlib import Path
import csv,sys,time
import numpy as np
import torch
from mc_rl.day_vision import DayVision
from mc_rl.hunter import choose_prey
from mc_rl.prey_surface import TerrainAwarePrey,continuous_stone
from mc_rl.prey_verify import RecallPrey
from scripts.prey_cache import read,training
from scripts.prey_u1_eval import frames,match
from scripts.eval_prey_recall import Cached


def extra_frames(root):
    for source,file in [('domain_expansion','domain_labels.csv'),('domain_expansion2','mine_labels.csv')]:
        folder = root/'runs/route4/p0'/source
        with (folder/file).open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                if row['status']=='ok':
                    yield source,folder/'images'/(row['frame_id']+'.png'),[
                        ('animal',*map(float,b.split(','))) for b in row['boxes'].split(';') if b]
    for path,truth in training(root):
        pigs = [('pig',*b[1:]) for b in truth if b[0]==2]
        if pigs:
            yield 'pig_train',path,pigs


def run(root,weights,out):
    torch.set_num_threads(4)
    primary = DayVision(root/'weights/prey.torchscript','cpu')
    secondary = DayVision(root/'runs/route4/p0/domain_expansion2/boost_domain2.torchscript','cpu')
    cache = Cached()
    models = dict(recall=RecallPrey(cache,weights),stone=TerrainAwarePrey(cache,weights),
                  backup=TerrainAwarePrey(cache,weights,secondary))
    for model in (primary,secondary):
        for _ in range(6):
            model.candidates(np.zeros((512,512,3),np.uint8),.15)
    with out.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('group frame variant gt tp fp selected_hit ms boxes'.split())
        for group,path,gt in list(frames(root))+list(extra_frames(root)):
            rgb = read(path)
            start = time.perf_counter()
            cache.boxes = primary.candidates(rgb,.15)
            base = time.perf_counter()-start
            for name,model in models.items():
                start = time.perf_counter()
                boxes = model.candidates(rgb,.30)
                chosen = choose_prey(boxes,0,None)
                ms = (base+time.perf_counter()-start)*1000
                hit = bool(chosen and len(match([chosen],gt))<len(gt))
                tp = len(gt)-len(match(boxes,gt))
                fp = None if group in ('sheep1650','pig_train') else len(boxes)-tp
                writer.writerow([group,path.name,name,len(gt),tp,fp,int(hit),round(ms,3),boxes])
            stream.flush()


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
