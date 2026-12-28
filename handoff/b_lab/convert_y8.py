"""Extract tensor keys only, using PyTorch >=2.6 in a separate preparation process."""
import hashlib,sys
from pathlib import Path
import torch
from torch import nn
src=Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()=="b4690eb0e57fd7736d8ecd6000546099f75e415dee7bee35fc70621297669c7c"
assert tuple(map(int,torch.__version__.split('.')[:2])) >= (2,6)
def skip_forward(obj,attr):
    if attr!='forward_fuse' or type(obj).__name__!="Conv":raise ValueError(attr)
    return None
allow=[set,nn.ModuleList,nn.Sequential,nn.SiLU,nn.Conv2d,nn.MaxPool2d,nn.Upsample,(skip_forward,"builtins.getattr")]
for module,names in {"modules.block":"Bottleneck C2f DFL SPPF","modules.conv":"Concat Conv","modules.head":"Detect","tasks":"DetectionModel"}.items():
    for name in names.split():
        allow.append(type(name,(nn.Module,),{"__module__":"ultralytics.nn."+module}))
with torch.serialization.safe_globals(allow):
    raw=torch.load(src,weights_only=True,map_location="cpu")
m=raw["model"]
print(m.names, m.yaml.get('scale'),m.yaml.get('nc'))
state=dict(m.state_dict())
print(len(state),list(state)[:3],list(state)[-3:])
assert all(type(v) is torch.Tensor and type(k) is str for k,v in state.items())
torch.save({"state":state,"names":m.names},src.with_name("cave_tensors.pt"))
