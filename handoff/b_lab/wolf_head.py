"""Tiny binary veto head. Operates on independent YOLO proposals, never creates new prey."""
import numpy as np,cv2,torch
from torch import nn

def net():
    layers=[]
    inputs=3
    for size in (12,20,24):
        layers.extend([nn.Conv2d(inputs,size,3,padding=1,bias=False),nn.BatchNorm2d(size),nn.ReLU(),nn.MaxPool2d(2)])
        inputs=size
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(24*3*3,2))

def crop(rgb,box,scale=1.10):
    x,y,w,h=box[:4]
    side=max(4,round(max(w,h)*scale*512))
    l,t=round(x*512-side/2),round(y*512-side/2)
    patch=rgb[max(0,t):min(512,t+side),max(0,l):min(512,l+side)]
    patch=cv2.copyMakeBorder(patch,max(-t,0),max(t+side-512,0),max(-l,0),max(l+side-512,0),cv2.BORDER_REPLICATE)
    return cv2.resize(patch,(24,24),interpolation=cv2.INTER_AREA)

def tensor(X):
    x=torch.from_numpy(np.stack(X).astype('float32')).permute(0,3,1,2).contiguous()
    lum=x.mean(1,keepdim=True)
    return torch.cat([((lum-lum.mean((2,3),keepdim=True))/(lum.std((2,3),keepdim=True)+6)).clip(-3,3),
              ((x[:,0:1]-x[:,1:2])/18).clip(-2,2),((x[:,1:2]-x[:,2:3])/18).clip(-2,2)],1)

def load(path):
    m=net()
    with np.load(path,allow_pickle=False) as f:
        m.load_state_dict({k:torch.from_numpy(f[k]) for k in f})
    return m.eval()

@torch.inference_mode()
def score(head,im,boxes):
    if not boxes:return []
    inputs=[crop(im,b,scale) for b in boxes for scale in (1.02,1.15,1.25)]
    return head(tensor(inputs)).view(-1,3,2).mean(1).softmax(1)[:,1].tolist()
