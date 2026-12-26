"""Optional RGB-only frozen SegFormer features plus a small trainable pixel head."""
import hashlib
from pathlib import Path

import cv2

from mc_rl.terrain_segmentation import CLASSES, model

LABELS = CLASSES + ('wood','ground_material','entity')
SHA = '6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9'


def backbone(path):
    import torch
    from safetensors.torch import load_file
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=SHA:
        raise ValueError('Unexpected SegFormer checkpoint')
    net = model()
    net.decode_head.classifier = torch.nn.Identity()
    weights = load_file(str(path))
    for key in ('weight','bias'):
        del weights['decode_head.classifier.'+key]
    net.load_state_dict(weights)
    return net.eval().requires_grad_(False)


def classifier():
    from torch import nn
    return nn.Sequential(nn.Linear(262,64), nn.ReLU(), nn.Linear(64,len(LABELS)))


def features(net, rgb, rays=False):
    """Row major cells. Sample the last, six-pixel-wide ray column at its own centre."""
    import torch
    import torch.nn.functional as F
    if rays and rgb.shape!=(480,854,3):
        raise ValueError('Expected the native Raytrace resolution')
    small = cv2.resize(rgb,(192,192),interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).float()/255.
    x = (x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    x = x.permute(2,0,1)[None]
    decoded = net(x).logits
    context = F.avg_pool2d(x,7,1,3,count_include_pad=False)
    if rays:
        y = (torch.arange(60)+.5)/60
        u = (torch.arange(107)*8+4).clamp_max(851)/854
        yy,xx = torch.meshgrid(y,u,indexing='ij')
        grid = torch.stack((xx,yy),dim=-1)[None]*2-1
        def sample(t):
            return F.grid_sample(t,grid,padding_mode='border',align_corners=False)
    else:
        def sample(t):
            return F.interpolate(t,(128,128),mode='bilinear',align_corners=False)
    f = F.normalize(sample(decoded),dim=1)*8
    return torch.cat([f,sample(x),sample(context)],dim=1)[0].flatten(1).T


def load_round2(folder):
    import torch
    root = Path(folder)
    net = backbone(root/'model.safetensors')
    head = classifier()
    head.load_state_dict(torch.load(root/'head.pt',map_location='cpu',weights_only=True))
    head.eval()

    @torch.inference_mode()
    def predict(rgb):
        p = head(features(net,rgb)).softmax(1)
        return p.T.reshape(len(LABELS),128,128).numpy()
    return predict
