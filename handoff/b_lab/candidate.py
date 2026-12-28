"""Optional integration entry. Import with this directory and the frozen package on sys.path."""
import hashlib
from pathlib import Path
from mobvision import Vision
from pilot_gate import Pilot
from attach import attach

WEIGHTS=Path(__file__).resolve().with_name("wolf_blend.npz")
EXPECTED="1cf916f940a6c7a85b770a8e2205833a601fab1cbea01f7c4511469016550b61"

class WolfVision(Vision):
    def __init__(self):
        self.load_wolf()

def candidate(*,cave=None,terrain=None,interval=6):
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Unexpected wolf weights')
    if cave is None:
        return Pilot(WolfVision(),WEIGHTS,monsters=False,caves=False,damage=False,terrain=terrain)
    from cave import Cave
    return Pilot(Cave(cave),WEIGHTS,terrain=terrain,interval=interval)

if __name__=='__main__':
    import torch, numpy as np
    torch.set_num_threads(1)
    blank=np.zeros((512,512,3),np.uint8)
    gate=candidate()
    s=dict(yaw=0,pitch=0,life=20,air=300)
    assert gate.step(blank,s,{'attack':1},'hunt')[0]['attack']==0
    assert gate.step(blank,s,{'attack':1},'coal')[0]['attack']==1
    print('wolf weights and V5.1 loaded')
