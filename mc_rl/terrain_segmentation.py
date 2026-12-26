"""Optional SegFormer-B0. Its only input is RGB, no history or game state."""
from pathlib import Path

import cv2
import numpy as np

CLASSES = ('other', 'lava', 'fire', 'water', 'sky')


def model():
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    config = SegformerConfig(num_labels=len(CLASSES), hidden_sizes=[32,64,160,256],
                             depths=[2,2,2,2], decoder_hidden_size=256)
    return SegformerForSemanticSegmentation(config)


def tensor(pov):
    import torch
    rgb = cv2.resize(pov, (128,128), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(rgb).permute(2,0,1).float().div(127.5).sub(1.)


def logits(net, batch):
    from torch.nn.functional import interpolate
    return interpolate(net(batch).logits, (128,128), mode='bilinear', align_corners=False)


def load_segmentation(weights, device='cpu'):
    import torch
    net = model()
    net.load_state_dict(torch.load(Path(weights), map_location='cpu', weights_only=True))
    net.to(device).eval()

    @torch.inference_mode()
    def predict(pov):
        return logits(net, tensor(pov)[None].to(device))[0].softmax(0).cpu().numpy()
    return predict
