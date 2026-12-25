"""Offline only. Input checkpoint from twoturtles/minecraft-fcos."""
import csv
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import fcos_resnet50_fpn

from scripts.prey_u1_eval import frames, match
from mc_rl.hunter import choose_prey

SHA = '992ed158715c14a05b7fcdce6a6cb76381f20912b6edcf99986d1002bff28963'
PREY = {'chicken','cow','pig','sheep'}


def load_model(checkpoint):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA:
        raise ValueError('Unexpected FCOS checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    classes = state['meta']['classes']
    model = fcos_resnet50_fpn(weights=None,weights_backbone=None,num_classes=len(classes),
                              min_size=640,max_size=640,score_thresh=.30,nms_thresh=.5)
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    return model, classes


class FCOSPrey:
    """CPU reference. The offline audit retains hostile entities and category names."""

    def __init__(self, checkpoint):
        self.model, self.classes = load_model(Path(checkpoint))

    @torch.inference_mode()
    def labeled(self, rgb, threshold=.30):
        if rgb.shape != (512,512,3) or rgb.dtype != np.uint8:
            raise ValueError('Expected 512-square RGB uint8')
        if not .01 <= threshold <= 1:
            raise ValueError('FCOS threshold must be in [0.01, 1]')
        self.model.score_thresh = threshold
        pred = self.model([torch.from_numpy(rgb if rgb.flags.writeable else rgb.copy()).permute(2,0,1).float()/255])[0]
        raw = []
        for (x,y,X,Y),score,k in zip(*(pred[key].tolist() for key in ('boxes','scores','labels'))):
            raw.append([(x+X)/1024,(y+Y)/1024,(X-x)/512,(Y-y)/512,score,self.classes[k]])
        return raw

    def candidates(self, pov, threshold=.25):
        return [b[:5] for b in self.labeled(pov,threshold) if b[5] in PREY]


@torch.inference_mode()
def run(root, checkpoint, out):
    torch.set_num_threads(4)
    detector = FCOSPrey(checkpoint)
    for _ in range(4):
        detector.labeled(np.zeros((512,512,3),dtype=np.uint8))
    with out.open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow('model group frame stage gt pred tp fp missed ms boxes'.split())
        for group,path,gt in frames(root):
            with Image.open(path) as im:
                rgb = np.array(im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR))
            start = time.perf_counter()
            raw = detector.labeled(rgb)
            ms = (time.perf_counter()-start)*1000
            prey = [b for b in raw if b[5] in PREY]
            eligible = [b for b in prey if choose_prey([b[:5]],0,None) is not None]
            for stage, boxes in [('raw',raw),('prey',prey),('eligible',eligible)]:
                missed = match(boxes,gt)
                tp = len(gt)-len(missed)
                writer.writerow(['fcos',group,path.name,stage,','.join(b[0] for b in gt),
                                 len(boxes),tp,'' if group == 'sheep1650' else len(boxes)-tp,
                                 ','.join(gt[i][0] for i in sorted(missed)),round(ms,3),boxes])
            stream.flush()


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
