"""Offline, torch-only weights. Keep model architecture in the pinned local ultralytics package."""
import numpy as np
import torch, cv2
from mobvision import Vision

class Cave(Vision):
    def __init__(self,checkpoint,side=384,with_wolf=True):
        from ultralytics.nn.tasks import DetectionModel
        self.side=side
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.labels={15:"creeper",16:"skeleton",17:"spider",18:"zombie"}
        assert all(state["names"][k]=="{%d: '%s'}"%(k,v) for k,v in self.labels.items())
        self.net=DetectionModel('yolov8m.yaml',nc=19,verbose=False).eval()
        self.net.fuse(verbose=False)
        self.net.load_state_dict(state["state"],strict=True)
        if with_wolf:self.load_wolf()

    @torch.inference_mode()
    def hostiles(self,rgb,bright=True):
        s=self.side
        img=cv2.resize(rgb,(s,s),interpolation=cv2.INTER_LINEAR)
        if bright and img[::10,::10].mean()<60:
            img=cv2.LUT(img,np.uint8(np.rint(255*np.power(np.arange(256)/255,.52))))
        im=torch.from_numpy(img.transpose(2,0,1).copy()).float().div_(255).unsqueeze(0)
        raw=self.net(im)[0][0].T
        vals,ids=raw[:,4:].max(1)
        chosen=torch.where((vals>.03)&(ids>=15))[0]
        out=[]
        for i in chosen[vals[chosen].argsort(descending=True)].tolist():
            x,y,w,h=box=(raw[i,:4]/s).tolist()
            if not min(w,h)>0:continue
            for _,_,(xx,yy,ww,hh) in out:
                a=max(0,min(w,ww,(w+ww)/2-abs(x-xx)))*max(0,min(h,hh,(h+hh)/2-abs(y-yy)))
                if a/(w*h+ww*hh-a)>.4:break
            else:
                out.append((self.labels[int(ids[i])],round(float(vals[i]),5),box))
                if len(out)>=12:break
        return out
