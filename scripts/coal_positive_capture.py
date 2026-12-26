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
        for i,(x,z,y) in enumerate([(5,0,65),(0,6,66),(-9,0,66),(0,-10,65)]):
            a,b=(0,12) if x else (12,0)
            xml+=cuboid(x-a,64,z-b,x+a,73,z+b,'stone')
        for x,z,y in [(5,0,65),(0,6,66),(-9,0,66),(0,-10,65)]:
            xml+=cuboid(x,y,z,x,y,z,self.material)
        return [handlers.DrawingDecorator(xml)]

def capture(root,kind):
    dest=root/kind
    dest.mkdir(parents=True,exist_ok=False)
    Walls.material=kind
    spec=Walls(90419,resolution=(512,512))

    env=SurviveDayWrapper(spec.make(),action_repeat=1,strip_reward=True)
    try:
        obs=env.reset()
        for _ in range(20):obs=env.step(env.action_space.no_op())[0]
        with (dest/'views.jsonl').open('w',buffering=1) as f:
            for dist,base in [(5,-90),(9,90),(6,0),(10,180)]:
                for angle in [0,-8,8,-16,16,-23,23,-26,26,-29,29,-32,32,-34,34]:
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
