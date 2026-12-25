"""Offline, batch-one GPU depth benchmark. Run after terrain_diagnosis."""
import json
from itertools import groupby
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from scripts.depth_compare import early, geometry, save, confusion
from scripts.depth_infer import ROOT, SAMPLES, MODELS, predictor, read

OUT = ROOT/'runs/route4/gpu_depth'


def frames():
    cache = ROOT/'runs/route4/nav/vision_rgb'
    if (SAMPLES/'cases.csv').exists():
        cases = read(SAMPLES/'cases.csv')
        cache = SAMPLES/'rgb'
    else:
        cases = json.loads((cache/'meta.json').read_text())
        for r in cases:
            r['pitch'] = r['s']['pitch']
    refs = {r['file'] for r in cases if r['sample'] == 'fall'}
    for r in cases:
        if r['sample'] in ('interval', 'high'):
            yield r, cache/r['file']
    windows = read(SAMPLES/'falls.csv')
    for key, rows in groupby(windows, lambda r: (r['version'], r['seed'], r['event'])):
        seq = list(rows)
        ref, = [r for r in seq if r['file'] in refs]
        for r in early(seq, ref, int(ref['event'])):
            yield dict(r, sample='early', group='_'.join(key)), SAMPLES/'rgb'/r['file']


def evaluate(model, half, inputs, side=None):
    torch.cuda.reset_peak_memory_stats()
    predict = predictor(model, device='cuda', half=half, da_side=side)

    def infer(im, pitch):
        crop = im.crop((172,172,340,340)).resize((512,512), Image.Resampling.BICUBIC)
        z = predict(crop)
        if not np.isfinite(z).all():
            raise ValueError(f'Nonfinite depth for {model}, mixed={half}')
        return geometry(z, pitch)

    for _ in range(10):
        infer(inputs[0][1], 0.)
    rows = []
    for meta, image in inputs:
        start = perf_counter()
        height, distance = infer(image, float(meta['pitch']))
        ms = (perf_counter()-start)*1000
        rows.append(dict(file=meta['file'], sample=meta['sample'], group=meta.get('group'),
                         obstacle=meta.get('obstacle'), drop=meta.get('drop'),
                         height=height, distance=distance, ms=ms))
    name = model + ('_amp' if half else '_fp32')
    if side is not None:
        name += f'_{side}'
    save(OUT/(name+'.csv'), rows)
    fixed = [r for r in rows if r['sample']=='interval']
    p50, p95 = np.percentile([r['ms'] for r in rows], [50,95])
    result = dict(model=name, frames=len(rows), median=p50, p95=p95,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  wall=confusion(fixed,'obstacle',lambda r:r['distance'] is not None and r['distance']<1.5))
    groups = {r['group'] for r in rows if r['group']}
    result['events'] = len(groups)
    for cutoff in (2,3):
        hits = [r for r in rows if r['height'] is not None and r['height']>=cutoff]
        result[str(cutoff)] = dict(early=len({r['group'] for r in hits if r['group']}),
                                   high=sum(r['sample']=='high' for r in hits),
                                   safe=sum(r['sample']=='interval' and r['drop']=='0' for r in hits))
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    inputs = [(r, Image.open(path).convert('RGB')) for r,path in frames()]
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, runs=[])
    configs = [(model, half, None) for model in reversed(MODELS) for half in (False,True)]
    configs.extend(('da2mc', True, side) for side in (336,252))
    for model, half, side in configs:
        result = evaluate(model, half, inputs, side)
        print(result)
        report['runs'].append(result)
        (OUT/'summary.json').write_text(json.dumps(report,indent=2))
