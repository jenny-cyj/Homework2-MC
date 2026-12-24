"""Optional T1 variants. Consume RGB and YOLO proposals only, no entity state."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mc_rl.adaptive_aim import AdaptiveAim
from mc_rl.focus import FocusPrey
from mc_rl.hunter import choose_prey

CHECKPOINT = Path(__file__).resolve().parents[1]/'runs/track/sam2.1_hiera_tiny.pt'
CONFIG = 'configs/sam2.1/sam2.1_hiera_t.yaml'


def metadata(version):
    if version=='T3':
        import ultralytics, lap
        return dict(ultralytics=ultralytics.__version__,lap=lap.__version__)
    import subprocess, sam2
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(sam2.__file__).parent,text=True)
    return dict(sam2=revision.strip(),sam_config=CONFIG,mask_device='cuda',mask_size=512,
                checkpoint=sha256(CHECKPOINT.read_bytes()).hexdigest())


class BotPrey(FocusPrey):
    """Follow only the first chosen BoT-SORT ID until normal T1 release."""
    def clear(self):
        super().clear()
        self.tracker = self.identity = None

    def start(self):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import ROOT, yaml_load
        args = SimpleNamespace(**yaml_load(ROOT/'cfg/trackers/botsort.yaml'))
        args.with_reid = False
        args.gmc_method = 'sparseOptFlow'
        # T1 decisions at 10 Hz. Keep lost IDs through the 24-tick search.
        args.track_buffer = 36
        return BOTSORT(args,frame_rate=10)

    def select(self, boxes, pov, s):
        if self.tracker is None:
            first = choose_prey(boxes,s['yaw'],None)
            if first is None:
                return None,'none'
            self.tracker = self.start()
            index = next(i for i,b in enumerate(boxes) if tuple(b)==tuple(first[:5]))
        array = np.asarray(boxes,dtype=np.float32).reshape(-1,5)
        proposals = SimpleNamespace(xywh=array[:,:4]*512,conf=array[:,4],
                                    cls=np.zeros(len(boxes),dtype=np.float32))
        tracks = self.tracker.update(proposals,np.ascontiguousarray(pov[:,:,::-1]))
        for tr in tracks:
            identity, idx = int(tr[4]),int(tr[-1])
            if self.identity is None and idx==index:
                self.identity = identity
            if self.identity==identity:
                return list(boxes[idx]),'botsort'
        if self.identity is None:
            self.tracker = None
        return None,'missing'


def iou(a,b):
    def overlap(x,y,w,h):
        return max(0.,min(x+w/2,y+h/2)-max(x-w/2,y-h/2))
    area = overlap(a[0],b[0],a[2],b[2])*overlap(a[1],b[1],a[3],b[3])
    return area / max(1e-8,a[2]*a[3]+b[2]*b[3]-area)


@lru_cache(maxsize=1)
def network():
    from sam2.build_sam import build_sam2
    return build_sam2(CONFIG,str(CHECKPOINT),device='cuda',mode='eval',
                      hydra_overrides_extra=['model.image_size=512'])


def image_tensor(pov, device):
    """MineRL may supply a vertically flipped NumPy view with negative strides."""
    import torch
    rgb = np.ascontiguousarray(pov)
    return torch.as_tensor(rgb,device=device).permute(2,0,1)[None].float()/255


class MaskStream:
    """One conditioning frame and a bounded history for online SAM 2.1."""
    def __init__(self,model=None):
        import torch
        self.model = network() if model is None else model
        self.mean = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        self.outputs = dict(cond_frame_outputs={},non_cond_frame_outputs={})
        self.i = 0

    def advance(self,pov,prompt=None):
        import torch
        from torch.nn.functional import interpolate
        m = self.model
        n = m.image_size
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            image = image_tensor(pov,'cuda')
            image = interpolate(image,(n,n),mode='bilinear',align_corners=False)
            features = m.forward_image((image-self.mean)/self.std)
            _,feats,pos,sizes = m._prepare_backbone_features(features)
            points = None
            if prompt is not None:
                u,v,w,h = prompt[:4]
                coords = [[[u-w/2,v-h/2],[u+w/2,v+h/2]]]
                points = dict(point_coords=torch.tensor(coords,device='cuda')*n,
                              point_labels=torch.tensor([[2,3]],dtype=torch.int32,device='cuda'))
            out = m.track_step(self.i,self.i==0,feats,pos,sizes,points,None,
                               self.outputs,max(self.i+1,m.max_obj_ptrs_in_encoder))
            bucket = self.outputs['non_cond_frame_outputs' if self.i else 'cond_frame_outputs']
            bucket[self.i] = {k:out[k] for k in ('maskmem_features','maskmem_pos_enc','obj_ptr')}
            bucket.pop(self.i-max(m.max_obj_ptrs_in_encoder,m.num_maskmem),None)
            self.i += 1
            mask = (out['pred_masks'][0,0]>0).cpu().numpy()
        y,x = np.nonzero(mask)
        if len(x)<24:
            return None
        h,w = mask.shape
        return [(int(x.min())+int(x.max())+1)/(2*w),(int(y.min())+int(y.max())+1)/(2*h),
                (int(x.max())-int(x.min())+1)/w,(int(y.max())-int(y.min())+1)/h]


class MaskPrey(FocusPrey):
    """Prompt once per lock. Bridge at most six ticks without YOLO agreement."""
    stream_type = MaskStream

    def clear(self):
        super().clear()
        self.stream = self.confirmed = None

    def select(self,boxes,pov,s):
        if self.stream is None:
            first = choose_prey(boxes,s['yaw'],None)
            if first is None:
                return None,'none'
            self.stream = self.stream_type()
            self.stream.advance(pov,first)
            self.confirmed = s['ticks']
            return list(first[:5]),'prompt'
        mask = self.stream.advance(pov)
        if mask is None:
            return None,'missing'
        match = max(boxes,key=lambda b:iou(mask,b),default=None)
        if match is not None and iou(mask,match)>=.22:
            self.confirmed = s['ticks']
            return list(match),'mask_match'
        if not boxes and s['ticks']-self.confirmed<=6 and max(mask[2:])<.85:
            # Weak continuation, never a new target.
            return mask+[.24],'mask_only'
        return None,'missing'


class BotAim(AdaptiveAim):
    def __init__(self,trunk,prey):
        super().__init__(trunk,prey)
        self.prey = BotPrey(prey)


class MaskAim(AdaptiveAim):
    def __init__(self,trunk,prey):
        super().__init__(trunk,prey)
        self.prey = MaskPrey(prey)
