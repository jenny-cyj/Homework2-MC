"""Local RGB classifier. No position inputs or privileged observations."""
from torch import nn

def trunk_net():
    stages=[]
    c=3
    for channels,stride in [(16,2),(20,1),(32,2),(32,1),(40,1),(32,1)]:
        stages.extend([nn.Conv2d(c,channels,3,stride,1,bias=False),
                       nn.BatchNorm2d(channels),nn.SiLU()])
        c=channels
    return nn.Sequential(*stages,nn.Conv2d(c,1,1))
