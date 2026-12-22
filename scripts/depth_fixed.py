"""Extend the cropped-input comparison to the remaining fixed-interval samples."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from scripts.depth_crop import measure
from scripts.depth_infer import BASE, MODELS, read, check_assets, digest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error('Invalid run name')
    root = BASE/args.run
    extra = root/'fixed'
    rows = [r for r in read(root/'frames.csv') if r['sample']=='interval' and r['safe_slope']!='1']
    used = json.loads((root/'crop/plan.json').read_text())['names']
    if any(r['file'] in used for r in rows):
        raise ValueError('Overlap with the main cropped comparison')
    check_assets()
    (extra/'crop').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/'plan.json',extra/'plan.json')
    spec = dict(names=[r['file'] for r in rows],source=digest(Path(__file__)),
                crop=digest(Path(__file__).with_name('depth_crop.py')),inputs=digest(root/'plan.json'))
    manifest = extra/'crop/plan.json'
    if manifest.exists() and json.loads(manifest.read_text())!=spec:
        raise ValueError('Different inputs or code')
    manifest.write_text(json.dumps(spec,indent=2))
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    for m in MODELS:
        measure(extra,m,rows)
