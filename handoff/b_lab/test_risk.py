"""No simulator or GPU needed. Run next to test_gate.py with B_ROOT configured."""
from unittest.mock import patch
import numpy as np
from archer import BowWatch,proposals
from threat import Manager
from near_veto import near_nonprey

class Detector:
    def hostiles(self,rgb):return []
    def wolves(self,rgb,extra):return []

def test():
    image=np.full((512,512,3),35,np.uint8)
    assert not proposals(image)
    # Only the two ear patches are dark. A pale muzzle alone must not veto.
    im=np.full_like(image,205)
    b=(.5,.69,.2,.42,.72)
    unknown=[.01,.08,.01,.02,.02,.03,.83]
    assert not near_nonprey(im,b,unknown)
    im[337:356,211:242]=30
    assert not near_nonprey(im,b,unknown)
    im[337:356,270:301]=30
    assert near_nonprey(im,b,unknown)
    assert not near_nonprey(im,b,[.02,.79,.01,.02,.02,.03,.11])
    assert not near_nonprey(im,(.12,)+b[1:],unknown)
    state=dict(yaw=0,pitch=7,life=20,air=300,x=0,y=70,z=0)
    req=dict(forward=1,attack=1)
    def make(active=True,**kwargs):
        return Manager(Detector(),bow=BowWatch(active),**kwargs)
    q=[dict(box=[.41,.48,.05,.22])]
    def go(gate,**changes):return gate.step(image,dict(state,**changes),req,"coal")
    with patch("archer.proposals",return_value=q):
        a=make()
        assert all(go(a)[0]==req for _ in range(3))
        act,info=go(a)
        assert not act.get('attack') and info['enter']=='bow_risk' and info['safety']=='inspect'
        assert 90<abs(a.goal)<130
        assert not info['detections']
        a.reset()
        assert go(a)[0]==req
        a=make()
        for _ in range(3):go(a,yaw=179)
        assert go(a,yaw=-179)[1]['enter']=='bow_risk'
        a=make()
        for _ in range(3):go(a)
        assert go(a,yaw=90)[0]==req
        a=make()
        for _ in range(3):go(a)
        act,info=go(a,air=288)
        assert info['reason']=='defer_recovery' and info['bow_defer'] and not a.mode
        assert all(go(a)[0]==req for _ in range(3))
        a=make(False)
        assert all(go(a)[0]==req for _ in range(8))
        for a in (make(enabled=False),make(monsters=False)):
            for _ in range(8):
                act,info=go(a)
                assert 'bow_hints' not in info and req==act
        a=make()
        go(a)
        with patch('archer.proposals',return_value=[]):
            assert all(go(a)[0]==req for _ in range(11))
        assert go(a)[0]==req
    print('near non-prey and bow cues passed')

if __name__=='__main__':test()
