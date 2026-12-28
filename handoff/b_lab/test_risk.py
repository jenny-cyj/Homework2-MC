"""No simulator or GPU needed. Run next to test_gate.py with B_ROOT configured."""
from unittest.mock import patch
import numpy as np
from skull import skull
from muzzle import muzzle_veto, tilted_veto, profile_veto, oblique_veto
import cv2
from low_light import rescue,suitable,water_view,clipped_side
from confirm import confirm,VerifiedWatch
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
    class Model:
        side=384
        def hostiles(self,img,bright=True):
            assert not bright
            if self.side==256:return [('skeleton',.95,[.01,.01,.08,.22])]
            return [('skeleton',.72,[.45,.46,.43,.68])]
    m=Model()
    result=confirm(m,image,[.5,.5,.1,.18])
    assert len(result)==1 and result[0]['side']==320 and m.side==384
    with patch("archer.proposals",return_value=q):
        a=Manager(Detector(),bow=VerifiedWatch(m))
        cmd,info=go(a)
        assert info['bow_confirmation'] and cmd==req
        for _ in range(3):cmd,info=go(a)
        assert 'bow_confirmation' not in info and cmd==req
        a.reset()
        assert 'bow_confirmation' not in go(a,air=280)[1]
    # A frontal wolf-like muzzle must include dark nose, pale bridge and ears.
    b=(.5,.5,.375,.625,.7)
    sample=np.full_like(image,199)
    face=np.full((80,48,3),195,np.uint8)
    face[20:25,5:17]=25
    face[20:25,31:43]=25
    face[40:71,12:34]=[205,166,135]
    sample[96:416,160:352]=np.repeat(np.repeat(face,4,0),4,1)
    assert not muzzle_veto(sample,b,unknown)
    face[58:69,19:25]=24
    sample[96:416,160:352]=np.repeat(np.repeat(face,4,0),4,1)
    assert muzzle_veto(sample,b,unknown)
    assert not muzzle_veto(sample,b,[.01,.75,.03,.02,.05,.10,.04])
    for angle in (-8.,8.):
        rot=cv2.getRotationMatrix2D((256,256),angle,1.)
        turned=cv2.warpAffine(sample,rot,(512,512))
        assert tilted_veto(turned,b,unknown)
        assert not tilted_veto(turned,b,[.01,.75,.03,.02,.05,.10,.04])
    # Two black eyes, tan bridge and a matching tip must co-occur.
    animal=np.full_like(image,190)
    animal[322:374,225:265]=[209,172,138]
    animal[319:325,226:235]=17
    animal[319:325,254:263]=17
    b=(.5,.62,.26,.32,.7)
    sheep_like=[.02,.58,.03,.05,.04,.01,.27]
    assert not profile_veto(animal,b,sheep_like)
    animal[367:375,236:249]=13
    assert profile_veto(animal,b,sheep_like)
    assert not profile_veto(animal,b,[0,.96,0,0,0,0,.04])
    assert not profile_veto(animal,(.26,)+b[1:],sheep_like)
    animal[319:325,254:263]=196
    assert not profile_veto(animal,b,sheep_like)
    # The oblique criterion needs both eyes, an elongated bridge and a dark tip.
    points=np.float32([[218,293],[248,299],[221,335]])
    transform=cv2.getAffineTransform(np.float32([[10,20],[42,20],[26,52]]),points)
    local=np.full((64,52,3),193,np.uint8)
    local[22:51,10:43]=[216,168,140]
    local[24:50,21:31]=87
    def projected():
        return cv2.warpAffine(local,transform,(512,512),flags=cv2.INTER_NEAREST,borderValue=(80,80,80))
    loc=(.48,.57,.20,.24,.58)
    local[15:25,5:15]=21
    local[15:25,37:47]=21
    assert not oblique_veto(projected(),loc,sheep_like)
    local[46:58,20:32]=19
    assert oblique_veto(projected(),loc,sheep_like)
    assert not oblique_veto(projected(),loc,[.01,.89,.01,.02,.03,.02,.02])
    assert oblique_veto(np.ascontiguousarray(projected()[:,::-1]),(.52,)+loc[1:],sheep_like)
    flat=np.full_like(image,27)
    assert not skull(flat)
    face=np.full_like(image,38)
    face[240:268,150:330]=13
    face[180:208,150:210]=13
    assert not skull(face)
    face[180:208,270:330]=13
    assert skull(face)
    assert not suitable(image)
    dim=np.full_like(image,18)
    dim[:80]=10
    assert suitable(dim)
    with patch("cave.Cave.hostiles",return_value=[("skeleton",.81,[.5,.5,.3,.55])]):
        found=rescue(m,dim)
        assert found[0][-1]=='center' and found[0][2][0]==.5
    with patch("cave.Cave.hostiles",return_value=[("skeleton",.59,[.5,.5,.3,.55])]):
        assert not rescue(m,dim)
    with patch("cave.Cave.hostiles",side_effect=[[],[],[("skeleton",.81,[.6,.4,.14,.31])]]):
        z=rescue(m,dim,focus=True)
        assert z[0][-1]=='focus' and abs(z[0][2][0]*512-266)<.01
    with patch("cave.Cave.hostiles",side_effect=[[],[],[("skeleton",.69,[.6,.4,.14,.31])]]):
        assert not rescue(m,dim,focus=True)
    with patch("threat.blank",return_value=False),patch("threat.entry",return_value=True):
        for enabled in (True,False):
            gate=Manager(Detector(),interval=6)
            gate.det.focus=enabled
            gate.next_scan=6
            with patch.object(gate.det,'hostiles',return_value=[('skeleton',.83,[.5,.5,.02,.06])]) as spy:
                go(gate)
                _,out=go(gate)
                assert out['reason']==('skeleton' if enabled else 'unlit_entry')
                assert spy.call_count==int(enabled)
        gate=Manager(Detector(),interval=6)
        gate.det.focus=True
        with patch.object(gate.det,'hostiles') as spy:
            go(gate,air=290)
            go(gate,air=290)
            assert not spy.called
    # A second observation must corroborate an ambiguous mining view.
    ore=('skeleton',.67051,[.498,.348,.467,.699])
    def bore(g,**kw):return g.step(image,dict(state,pitch=56,**kw),{'attack':1},'bore')
    with patch("threat.blank",return_value=False):
        for det,expected in [([ore],'repeat'),([],None)]:
            g=Manager(Detector(),mining_check=True)
            with patch.object(g.det,'hostiles',side_effect=[[ore],det]) as spy:
                act,j=bore(g)
                assert j['mining_check']=='pending' and act['attack']==1 and not j['takeover']
                _,j=bore(g)
                assert j.get('mining_check')==expected and j['takeover']==bool(det)
                assert spy.call_count==2
            g.reset()
            assert g.ore_review<0
        for cases,reason in [([('skeleton',.81,ore[2])],'skeleton'),([ore,('creeper',.72,ore[2])],'creeper'),
                             ([('skeleton',.62,[.4,.45,.14,.4])],'skeleton')]:
            g=Manager(Detector(),mining_check=True)
            with patch.object(g.det,'hostiles',return_value=cases):
                assert bore(g)[1]['enter']==reason
        g=Manager(Detector(),mining_check=True)
        with patch.object(g.det,'hostiles',return_value=[ore]):
            g.hp=20
            assert bore(g,life=18)[1]['enter']=='skeleton'
            assert bore(g,air=290)[1]['reason']=='defer_recovery'
        g=Manager(Detector())
        with patch.object(g.det,'hostiles',return_value=[ore]):
            assert bore(g)[1]['enter']=='skeleton'
    mixed=dim.copy()
    mixed[:60,:,2]=67
    with patch("cave.Cave.hostiles",side_effect=[[ore],[ore]]):
        assert water_view(m,mixed)[0][-1]=='water_gray'
    with patch("cave.Cave.hostiles",side_effect=[[ore],[('skeleton',.85,[.2,.6,.1,.1])]]):
        assert not water_view(m,mixed)
    with patch("cave.Cave.hostiles",side_effect=[[ore],[]]):
        assert not water_view(m,mixed)
    assert not water_view(m,dim)
    assert clipped_side([.954,.38,.094,.26]) and clipped_side([.046,.38,.094,.26])
    assert not clipped_side([.49,.5,.05,.10])
    assert not clipped_side([.8,.6,.4,.72])
    print('near non-prey and bow cues passed')

if __name__=='__main__':test()
