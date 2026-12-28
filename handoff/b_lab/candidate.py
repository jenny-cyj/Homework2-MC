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

def candidate(*,cave=None,terrain=None,interval=6,near=False,muzzle=False,tilt=False,profile=False,focus=False,mining_check=False,water_contrast=False,bow=None,verify_bow=False,low_light=False):
    if mining_check and cave is None:raise ValueError("mining_check requires a Cave checkpoint")
    if water_contrast and not low_light:raise ValueError("water_contrast requires low_light")
    if focus and not low_light:raise ValueError("focus requires low_light")
    if low_light and cave is None:raise ValueError("low_light requires a Cave checkpoint")
    if verify_bow and not bow:raise ValueError("choose a bow mode first")
    if bow not in (None,"observe","active") or (bow and cave is None):
        raise ValueError("bow requires the hostile branch and observe or active mode")
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Unexpected wolf weights')
    if cave is None:
        return Pilot(WolfVision(),WEIGHTS,monsters=False,caves=False,damage=False,terrain=terrain,near=near,muzzle=muzzle,tilt=tilt,profile=profile)
    from cave import Cave
    from archer import BowWatch
    watch=BowWatch(active=bow=="active") if bow else None
    if low_light:
        from low_light import LowLight
        model=LowLight(cave)
        model.focus=focus
        model.water_contrast=water_contrast
    else:
        model=Cave(cave)
    if verify_bow:
        from confirm import VerifiedWatch
        watch=VerifiedWatch(model,active=bow=="active")
    return Pilot(model,WEIGHTS,terrain=terrain,interval=interval,near=near,muzzle=muzzle,tilt=tilt,profile=profile,bow=watch,mining_check=mining_check)

if __name__=='__main__':
    import torch, numpy as np
    torch.set_num_threads(1)
    blank=np.zeros((512,512,3),np.uint8)
    gate=candidate()
    s=dict(yaw=0,pitch=0,life=20,air=300)
    assert gate.step(blank,s,{'attack':1},'hunt')[0]['attack']==0
    assert gate.step(blank,s,{'attack':1},'coal')[0]['attack']==1
    print('wolf weights and V5.1 loaded')
