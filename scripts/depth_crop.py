"""Match the model field of view via a central crop, then re-evaluate the paired subset."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from scripts.depth_infer import BASE, SAMPLES, MODELS, check_assets, predictor, digest, read
from scripts.depth_compare import geometry, save, DROP


def subset(root):
    # The extra controls were screened using movement only. No score-based selection.
    extra = [dict(r,sample='tilt',event='') for r in read(root/'tilt_controls/scores.csv')]
    frames = read(root/'frames.csv')
    return extra + [r for r in frames if r['early']=='1'] + [
        r for r in frames if r['sample']=='high' or r['safe_slope']=='1']


def measure(root,model,rows):
    folder = root/'crop'/model
    folder.mkdir(exist_ok=True)
    predict = predictor(model)
    meta = json.loads((root/'plan.json').read_text())
    results = []
    for i,r in enumerate(rows):
        name = r['file']
        tilt = r['sample']=='tilt'
        src = (root/'tilt_controls' if tilt else SAMPLES)/'rgb'/name
        if digest(src)!=(r['sha256'] if tilt else meta['images'][name]):
            raise ValueError('Input mismatch: '+name)
        path = folder/Path(name).with_suffix('.npy')
        if not path.exists():
            with Image.open(src) as im:
                # 2 * 119 * tan(35 deg) = 166.65 pixels, use an even width.
                crop = im.convert('RGB').crop((172,172,340,340)).resize((512,512),Image.Resampling.BICUBIC)
            t = perf_counter()
            z = predict(crop)
            elapsed = perf_counter()-t
            tmp = folder/(path.stem+'.part.npy')
            np.save(tmp,z,allow_pickle=False)
            tmp.replace(path)
            if i%10==0:
                print(model,i+1,len(rows),round(elapsed,3),flush=True)
        else:
            z = np.load(path,allow_pickle=False)
        d,w = geometry(z,float(r['pitch']))
        results.append(dict(file=name,sample='slope' if r['sample']=='interval' else
                            ('early' if r['event'] else r['sample']),event=r['event'],
                            depth=d,distance=w,drop=int(d is not None and d>=DROP),sha256=digest(path)))
    save(folder/'results.csv',results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error('Invalid run name')
    check_assets()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    root = BASE/args.run
    rows = subset(root)
    (root/'crop').mkdir(exist_ok=True)
    spec = dict(names=[r['file'] for r in rows],source=digest(Path(__file__)),
                inputs=digest(root/'plan.json'),geometry=digest(root/'depth_compare.py'))
    manifest = root/'crop'/'plan.json'
    if manifest.exists() and json.loads(manifest.read_text())!=spec:
        raise ValueError('Different input list or code')
    manifest.write_text(json.dumps(spec,indent=2))
    for m in MODELS:
        measure(root,m,rows)
