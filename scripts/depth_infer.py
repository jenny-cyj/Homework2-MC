"""Offline depth inference on the frozen B review frames. Never imported by submission."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT/'runs/route4/b_review'
SAMPLES = REVIEW/'terrain_b18'
BASE = REVIEW/'depth_v3'
ASSETS = BASE/'assets'
MODELS = ('depth4mc', 'da2mc')
REPOS = {
    'depth4mc': ('JulianBvW/Depth4MC-Minecraft-Depth-Estimation',
                 '4e9d8c11ed4bf54098a0893417df7e5ce55b7293'),
    'da2mc': ('thealper2/depth-anything-v2-base-minecraft',
              '4f06474cb625eb30a98821555d58384d32e27d39'),
}
FILES = {
    'model_final.pth': ('depth4mc','f5272f8380ca49a4489e2598c7eef536d3d8ed4a3a53b0fd1185371becab57d7'),
    'model.safetensors': ('da2mc','f31f8b3d780f11bf78a7a368bb0f978bf491932cfd1510097b6b434c49083d99'),
    'config.json': ('da2mc','760565382cb9b6f5534cb9509e5e742789dc2c11ad994329030925b612a74358'),
    'preprocessor_config.json': ('da2mc','d968153cc09b0f8d77eaa19ecb288030d2f8f147c679842eaf15f4e3c1a762df'),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def check_assets(fetch=False):
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, (model, expected) in FILES.items():
        path = ASSETS/name
        if fetch and not path.exists():
            import requests
            repo, commit = REPOS[model]
            part = path.with_suffix(path.suffix+'.part')
            url = f'https://huggingface.co/{repo}/resolve/{commit}/{name}'
            with requests.get(url, stream=True, timeout=(15,120)) as r:
                r.raise_for_status()
                with part.open('wb') as handle:
                    for block in r.iter_content(2**20):
                        handle.write(block)
            if digest(part) != expected:
                raise ValueError(f'Invalid download: {name}')
            part.replace(path)
        if digest(path) != expected:
            raise ValueError(f'Asset hash mismatch: {name}')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def inputs():
    unique = {}
    for table in ('cases','fall_windows'):
        for row in read(SAMPLES/f'{table}.csv'):
            name = row['file']
            if Path(name).name != name or not name.endswith('.png'):
                raise ValueError(name)
            if name in unique and any(row[k]!=unique[name][k] for k in ('version','seed','tick')):
                raise ValueError('Conflicting frame IDs')
            unique.setdefault(name,row)
    return list(unique)


class BlockDepth(nn.Module):
    """Depth4MC inference layout matching JulianBvW/Depth4MC and its state keys."""
    def __init__(self):
        super().__init__()
        widths = [3,64,128,256,512,1024]
        for i in range(1,6):
            self.add_module(f'enc_conv_{i}',self.pair(widths[i-1],widths[i]))
        for i in range(1,5):
            width = widths[-i]
            self.add_module(f'up_transpose_{i}', nn.ConvTranspose2d(
                width, width//2, 2, stride=2, output_padding=(0,int(i in (2,3)))))
            self.add_module(f'dec_conv_{i}', self.pair(width,width//2))
        self.out = nn.Conv2d(64,1,1)

    @staticmethod
    def pair(a,b):
        return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(True),
                             nn.Conv2d(b,b,3,padding=1),nn.ReLU(True))

    def forward(self, x):
        skip = []
        for i in range(1,6):
            if i > 1:
                x = F.max_pool2d(x,2)
            x = getattr(self,f'enc_conv_{i}')(x)
            if i < 5:
                skip.append(x)
        for i in range(1,5):
            up = getattr(self,f'up_transpose_{i}')(x)
            x = getattr(self,f'dec_conv_{i}')(torch.cat((skip.pop(),up),1))
        return self.out(x)


def predictor(which, *, device='cpu', half=False, da_side=None, assets=None):
    assets = ASSETS if assets is None else Path(assets)
    if which == 'depth4mc':
        net = BlockDepth()
        state = torch.load(assets/'model_final.pth',map_location='cpu',weights_only=True)
        net.load_state_dict(state,strict=True)
        net.eval().to(memory_format=torch.channels_last)
        # Keep vertical FOV on square screenshots. The original decoder needs
        # H divisible by 16, W mod 16 = 6. Reflect three pixels on each edge.
        mean, std = [.3955,.3832,.3661], [.1625,.1902,.2550]
        side = 480
    else:
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation
        from safetensors.torch import load_file
        cfg = DepthAnythingConfig.from_pretrained(assets,local_files_only=True)
        if cfg.depth_estimation_type != 'metric' or cfg.max_depth != 95:
            raise ValueError('Unexpected depth scale')
        net = DepthAnythingForDepthEstimation(cfg)
        net.load_state_dict(load_file(str(assets/'model.safetensors')),strict=True)
        net.eval()
        prep = json.loads((assets/'preprocessor_config.json').read_text())
        mean, std = prep['image_mean'],prep['image_std']
        side = prep['size']['height'] if da_side is None else da_side
        if side <= 0 or side % cfg.patch_size:
            raise ValueError('Input side must be a positive multiple of the patch size')
    net.to(device)
    if half and torch.device(device).type != 'cuda':
        raise ValueError('Mixed precision requires CUDA')
    mu, sigma = torch.tensor(mean), torch.tensor(std)

    @torch.inference_mode()
    @torch.autocast('cuda', enabled=half, dtype=torch.bfloat16 if which == 'depth4mc' else torch.float16)
    def predict(image, *, input_side=side):
        if image.size != (512,512) or image.mode != 'RGB':
            raise ValueError('Expected 512x512 RGB')
        if input_side != side and (which == 'depth4mc' or input_side <= 0 or input_side % cfg.patch_size):
            raise ValueError('Invalid input side for this model')
        frame = image.resize((input_side,input_side), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.array(frame)).float().div_(255).sub_(mu).div_(sigma).to(device)
        if which == 'depth4mc':
            x = torch.cat((x[:,1:4].flip(1),x,x[:,-4:-1].flip(1)),dim=1)
            z = net(x.permute(2,0,1)[None])[:,:,:,3:-3]
        else:
            z = net(pixel_values=x.permute(2,0,1)[None].contiguous()).predicted_depth[:,None]
        return F.interpolate(z.float(),size=(512,512),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error('Use an unused run name')
    check_assets(args.fetch)
    names = inputs()
    root = BASE/args.run
    root.mkdir(exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    from importlib.metadata import version
    code = [Path(__file__).resolve(), SAMPLES/'cases.csv',SAMPLES/'fall_windows.csv',
            SAMPLES/'fall_events.csv',ROOT/'annotations/route4_paths.csv']
    manifest = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    command=sys.argv,threads=args.threads,device='cpu',dtype='float32',python=platform.python_version(),
                    packages={n:version(n) for n in ['numpy','torch','Pillow','safetensors','transformers']},
                    cpu=next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                              if l.startswith('model name')),platform.processor()),
                    checkpoints=REPOS,hashes=FILES,source={str(p.relative_to(ROOT)):digest(p) for p in code},
                    images={name:digest(SAMPLES/'rgb'/name) for name in names})
    shutil.copyfile(__file__,root/'depth_infer.py')
    (root/'plan.json').write_text(json.dumps(manifest,indent=2))
    for which in args.models:
        folder = root/which
        folder.mkdir()
        predict = predictor(which)
        print(which, 'warmup', len(names),flush=True)
        with Image.open(SAMPLES/'rgb'/names[0]) as im:
            for _ in range(2):
                predict(im.convert('RGB'))
        with (folder/'timing.csv').open('w',newline='') as f:
            log = csv.writer(f)
            log.writerow(['file','ms','min','median','max','sha256'])
            for i,name in enumerate(names,1):
                with Image.open(SAMPLES/'rgb'/name) as im:
                    image = im.convert('RGB')
                t = perf_counter()
                z = predict(image)
                ms = 1000*(perf_counter()-t)
                if z.shape!=(512,512) or not np.isfinite(z).all():
                    raise ValueError(f'Bad depth map: {name}')
                target = folder/(Path(name).stem+'.npy')
                np.save(target,z,allow_pickle=False)
                log.writerow([name,round(ms,3),z.min(),np.median(z),z.max(),digest(target)])
                f.flush()
                if i in (1,2,len(names)) or i%20==0:
                    print(which,i,round(ms,1),np.percentile(z,[5,50,95]).round(2),flush=True)
        del predict


if __name__ == '__main__':
    main()
