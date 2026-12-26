"""Matched stone/ore views. Geometry known only to the offline evaluator."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.navigation_course import Course,cuboid,handlers,SurviveDayWrapper,ensure_display,require_java8
from mc_rl.features import snapshot
from PIL import Image

class Walls(Course):
    def create_agent_start(self):
        return [handlers.AgentStartPlacement(.5,64,-.25,0,0)]

    def create_server_decorators(self):
        xml=cuboid(-24,60,-24,24,63,24,'stone')
        for i in range(-13,14):
            height=68+(i*i+3*i)%5
            xml+=cuboid(i,64,8,i,height,11,'stone')
            xml+=cuboid(i,height+1,8,i,height+1,11,'grass')
            if abs(i)>2:
                xml+=cuboid(i,64,6,i,64+abs(i)%4,7,'stone')
        xml+=cuboid(-12,64,-10,12,72,-8,'stone')
        xml+=cuboid(-10,67,-7,10,70,1,'stone')
        xml+=cuboid(8,64,-7,10,72,7,'stone')
        xml+=cuboid(-9,64,-7,-3,67,-1,'stone')
        xml+=cuboid(3,64,-7,7,67,-1,'stone')
        xml+=cuboid(5,64,2,5,69,2,'log')
        xml+=cuboid(5,65,1,5,68,1,'leaves')
        xml+=cuboid(4,67,-2,6,69,3,'leaves')
        for x,y,z in [(1,66,8),(-1,65,-8),(8,65,1)]:
            xml+=cuboid(x,y,z,x,y,z,self.material)
        return [handlers.DrawingDecorator(xml)]

def capture(root,kind):
    dest=root/kind
    dest.mkdir(parents=True,exist_ok=False)
    Walls.material=kind
    spec=Walls(90439,resolution=(512,512))

    env=SurviveDayWrapper(spec.make(),action_repeat=1,strip_reward=True)
    try:
        obs=env.reset()
        for _ in range(20):obs=env.step(env.action_space.no_op())[0]
        with (dest/'views.jsonl').open('w',buffering=1) as f:
            for dist,base in [('cliff',0),('shade',180),('leaf',-80)]:
                for angle in [0,-6,6,-12,12,-18,18,-24,24,-30,30,-36,36,-42,42,-48,48]:
                    s=snapshot(obs)
                    a=env.action_space.no_op()
                    a['camera']=[0,(base+angle-s['yaw']+180)%360-180]
                    obs=env.step(a)[0]
                    for _ in range(5):obs=env.step(env.action_space.no_op())[0]
                    s=snapshot(obs)
                    name=f'{dist}_{angle}.png'
                    Image.fromarray(obs['pov']).save(dest/name)
                    print(json.dumps(dict(name=name,yaw=s['yaw'],pitch=s['pitch'],x=s['x'],z=s['z'])),file=f)
                print(kind,dist,s['yaw'],flush=True)
    finally:env.close()

if __name__=='__main__':
    ensure_display()
    require_java8()
    capture(Path(sys.argv[1]),sys.argv[2])
