"""Local RGB-only hostile detector. Load once per process. Never fetch weights at runtime."""
from pathlib import Path
import hashlib
import numpy as np
import torch
import cv2

FCOS_SHA="992ed158715c14a05b7fcdce6a6cb76381f20912b6edcf99986d1002bff28963"
CLASSES=("chicken","cow","creeper","enderman","pig","sheep","skeleton","spider","zombie")

class Vision:
    def __init__(self, checkpoint, side=384):
        from torchvision.models.detection import fcos_resnet50_fpn
        path=Path(checkpoint)
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1048576), b''): h.update(chunk)
        if h.hexdigest()!=FCOS_SHA:raise ValueError("Check FCOS SHA-256")
        state=torch.load(path,map_location="cpu",weights_only=True)
        if tuple(state["meta"]["classes"])!=CLASSES:raise ValueError("Wrong label order")
        self.net=fcos_resnet50_fpn(weights=None,weights_backbone=None,num_classes=len(CLASSES),
            min_size=side,max_size=side,score_thresh=.025,nms_thresh=.42,detections_per_img=24)
        self.net.load_state_dict(state["model_state_dict"])
        self.net.eval()
        del state
        self.load_wolf()
    def load_wolf(self):
        from mc_rl.day_vision import DayVision
        try:
            from mc_rl.p67_bvision import _load,verify,ROOT
        except ModuleNotFoundError:
            import os
            import unified_net as wrapper
            ROOT=Path(os.environ['B_ROOT'])
            folder=Path(wrapper.__file__).parent
        else:
            folder=verify()
            _,wrapper=_load(folder,True)

        # Separate from the online prey stream. Read proposals before the prey veto.
        self.proposals=DayVision(ROOT/"weights"/"prey.torchscript",device="cpu")
        self.classify=wrapper.classify
        self.wolf=wrapper.load(folder/"unified_prey.npz")
    @torch.inference_mode()
    def hostiles(self,rgb,bright=True):
        if bright and rgb[::12,::12].mean()<55:
            lut=np.uint8(np.rint(255*np.power(np.arange(256)/255,.52)))
            rgb=cv2.LUT(rgb,lut)
        im=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float().div_(255)
        pred=self.net([im])[0]
        out=[]
        for label,score,box in zip(pred["labels"].tolist(),pred["scores"].tolist(),pred["boxes"].tolist()):
            x,y,r,b=box
            out.append((CLASSES[label],round(score,5),[(r+x)/1024,(b+y)/1024,(r-x)/512,(b-y)/512]))
        return out
    @torch.inference_mode()
    def wolves(self,rgb,extra=()):
        from mc_rl.day_vision import decode
        im=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).unsqueeze(0)
        boxes=decode(self.proposals._predict(im),.06)[:14]+list(extra)
        boxes=[b for b in boxes if min(b[2:4])>.015]
        probs=self.classify(self.wolf,rgb,boxes)
        return [("wolf",round(q[5],5),list(map(float,b[:4]))) for q,b in zip(probs,boxes)]
