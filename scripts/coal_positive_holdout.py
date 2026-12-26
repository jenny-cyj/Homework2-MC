"""Matched stone/ore views. Geometry known only to the offline evaluator."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.navigation_course import Course,cuboid,handlers,SurviveDayWrapper,ensure_display,require_java8
from mc_rl.features import snapshot
from PIL import Image

class Walls(Course):
    def create_server_decorators(self):
        xml=cuboid(-24,60,-24,24,63,24,'stone')
        for i,(x,z,y) in enumerate([(0,7,65),(0,-11,66)]):
            a,b=(0,12) if x else (12,0)
            xml+=cuboid(x-a,64,z-b,x+a,73,z+b,'stone')
        for x,z,y in [(0,7,65),(0,-11,66)]:
            xml+=cuboid(x,y,z,x,y,z,self.material)
        return [handlers.DrawingDecorator(xml)]

def capture(root,kind):
    dest=root/kind
    dest.mkdir(parents=True,exist_ok=False)
    Walls.material=kind
    spec=Walls(90427,resolution=(512,512))

    env=SurviveDayWrapper(spec.make(),action_repeat=1,strip_reward=True)
    try:
        obs=env.reset()
        for _ in range(20):obs=env.step(env.action_space.no_op())[0]
        with (dest/'views.jsonl').open('w',buffering=1) as f:
            for dist,base in [(7,0),(11,180)]:
                for angle in [0,-10,10,-20,20,-30,30,-40,40,-48,48,-52,52,-55,55,-57,57,-59,59,-61,61,-63,63]:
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
