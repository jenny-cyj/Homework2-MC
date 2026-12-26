"""Four-tick movement and camera choices from current relative visual evidence."""
import numpy as np
import torch
from torch import nn

FEATURES=('abs_bearing','angle_near','range','near','confirmed','search','motion',
          'obstructed','rise','jump_lock','turn_aligned','momentum','blind_age')
# Symmetric: toward a measured bearing, or continue the chosen search sweep.
CAPS=np.array([0.,10.,24.])
MOVES=((),('forward',),('forward','jump'),('forward','left'),('forward','right'))


def encode(delta,dist,seen,scan,speed,slow,step,lock,last_turn,age):
    d=np.abs(delta)
    return np.clip(np.stack([d/90,d/24,dist/10,2-dist*.5,seen,scan,speed,slow,step,
                              lock/12,last_turn*np.sign(delta)/24,np.abs(last_turn)/24,age/16],-1),
                   -1,1).astype('float32')


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(len(FEATURES),64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.logits=nn.Linear(64,15)
        self.value=nn.Linear(64,1)
        for layer in self.modules():
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight,.01 if layer is self.logits else 1.)
                nn.init.zeros_(layer.bias)

    def forward(self,x):
        h=self.body(x)
        a=self.logits(h)
        a[:,6:9]=a[:,6:9].masked_fill(x[:,9:10]>0,-1.e8)
        return a,self.value(h).flatten()


def command(agent,delta,dist,kind,seen,slow,step,speed):
    x=encode(delta,dist,seen,kind=='scan',speed,slow,step,max(0,12+agent.jumps-agent.t),
             agent.last_turn*4,agent.t-agent.last_seen)
    logits,_=agent.actor(torch.from_numpy(x[None]))
    a=int(logits.argmax())
    keys=list(MOVES[a//3])
    if delta<0:
        keys=[{'left':'right','right':'left'}.get(k,k) for k in keys]
    turn=float(np.clip(delta,-CAPS[a%3],CAPS[a%3]))
    agent.trace.update(policy=True,features=x.tolist(),action=a,confidence=float(logits.softmax(-1).max()))
    return keys,turn
