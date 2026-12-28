import os,sys,numpy as np,io,json
sys.path.insert(0,os.environ['B_ROOT'])
from threat import Manager
from attach import attach
class Fake:
    seen=[]
    blockers=[]
    def hostiles(self,rgb):return self.seen
    def wolves(self,rgb,extra):return self.blockers
def run():
    s=dict(yaw=0,pitch=9,x=0,z=0,y=65,life=20,air=300)
    rgb=np.random.default_rng(991).integers(78,92,(512,512,1),np.uint8).repeat(3,2)
    d=Fake()
    cmd={'forward':1,'attack':1}
    box=[.5,.5,.3,.35]
    for stage in ('explore','wood','hunt','coal'):
        for k in ('creeper','skeleton','zombie'):
            d.seen=[(k,.93,box)]
            a=Manager(d)
            out,log=a.step(rgb,s,cmd,stage)
            assert log['enter']==k and not out.get('attack') and not out.get('forward')
            assert 90<abs(a.goal)<130 if k=='skeleton' else abs(a.goal)>130
            out,log=a.step(rgb,dict(s,yaw=a.goal),cmd,stage)
            assert log['safety']=='clear' and out['forward']==1
    for key,color in [('lava',[245,108,11]),('water',[20,50,220]),('dark_drop',[5,5,5])]:
        view=rgb.copy()
        view[320:]=color
        a=Manager(d)
        a.step(rgb,s,cmd,'wood')
        out,log=a.step(view,dict(s,yaw=a.goal),cmd,'wood')
        assert not out.get('forward') and log['safety']==key,log
    a=Manager(d,terrain=lambda im,state:dict(forward=False))
    a.step(rgb,s,cmd,'wood')
    for _ in range(4):
        out,log=a.step(rgb,dict(s,yaw=a.goal),cmd,'wood')
        assert not out.get("forward") and log['safety']=="c_veto"
    d.seen=[]
    _,log=a.step(rgb,s,cmd,'hunt')
    assert log['exit']=='no_safe_route'
    a=Manager(d)
    a.step(rgb,s,cmd,"hunt")
    out,log=a.step(rgb,dict(s,life=19),cmd,'hunt')
    assert log['enter']=='first_hit' and not out.get('attack')
    out,log=a.step(rgb,dict(s,air=290),{'jump':1,'attack':1},'water')
    assert out=={'jump':1,'attack':0} and log['exit']=='water_or_priority'
    a=Manager(d)
    d.blockers=[('wolf',.95,box)]
    for x in (False,True):
        a.enabled=x
        out,log=a.step(rgb,s,cmd,'hunt')
        assert out['attack']==int(not x) and log['takeover']==x
    d.blockers=[('wolf',.99,[.1,.1,.1,.1])]
    assert a.step(rgb,s,cmd,'hunt')[0]==cmd
    assert a.step(rgb,s,cmd,'coal')[0]==cmd
    view=rgb.copy()
    view[170:450,170:345]=9
    a.step(view,s,cmd,'wood')
    assert a.step(view,s,cmd,'wood')[1]['enter']=='unlit_entry'
    from submission import agent
    day=getattr(agent,'_day',agent)
    prev=day._next
    stream=io.StringIO()
    with attach(agent,Manager(d),stream):
        assert day._next is not prev and day._next.threat_hook
        d.seen=[('creeper',.96,box)]
        # Use the real scheduler's normal public observation cycle.
        class Space:
            def no_op(self):return {}
        class View:
            action_repeat=1
            action_space=Space()
        env=View()
        obs={'pov':rgb,'life_stats':{'life':20,'air':300},'location_stats':{'xpos':1,'ypos':65,'zpos':0,'pitch':9,'yaw':0}}
        out=agent(obs,env)
        assert day.trace['threat']['reason']=='creeper' and not out.get('attack')
        assert json.loads(stream.getvalue())['gate']['takeover']
    assert day._next==prev
    print(type(day).__name__,'passed')
    agent.close()
if __name__=='__main__':run()
