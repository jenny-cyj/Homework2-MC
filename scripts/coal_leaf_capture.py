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
        xml+=cuboid(6,64,-9,8,72,9,'stone')
        xml+=cuboid(3,64,2,3,70,2,'log')
        xml+=cuboid(3,65,1,3,69,1,'leaves')
        xml+=cuboid(3,67,-2,5,69,3,'leaves')
        xml+=cuboid(6,65,1,6,65,1,self.material)
        return [handlers.DrawingDecorator(xml)]

def capture(root,kind):
    dest=root/kind
    dest.mkdir(parents=True,exist_ok=False)
    Walls.material=kind
    spec=Walls(90440,resolution=(512,512))

    env=SurviveDayWrapper(spec.make(),action_repeat=1,strip_reward=True)
    try:
        obs=env.reset()
        for _ in range(20):obs=env.step(env.action_space.no_op())[0]
        with (dest/'views.jsonl').open('w',buffering=1) as f:
            for dist,base in [('leaf',-72)]:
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
