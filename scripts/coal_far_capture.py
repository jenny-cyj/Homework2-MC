"""Controlled quarry in seeded worlds. Only the cavity, roof and floor are drawn."""
from pathlib import Path
import sys,json
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.navigation_course import cuboid,handlers,SurviveDayWrapper,ensure_display,require_java8
from survive_day.survive_specs import SurviveDayEnvSpec
from mc_rl.features import snapshot

class Quarry(SurviveDayEnvSpec):
    def create_agent_start(self):
        return [handlers.AgentStartPlacement(.5,37,.5,0,0)]
    def create_server_decorators(self):
        xml=cuboid(-12,36,-12,12,36,12,'stone')
        xml+=cuboid(-12,58,-12,12,58,12,'glass')
        xml+=cuboid(-12,59,-12,12,118,12,'air')
        xml+=cuboid(-12,37,-12,12,57,12,'air')
        return [handlers.DrawingDecorator(xml)]
    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=3000),
                handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(False)]

def capture(out,seed):
    path=out/str(seed)
    path.mkdir(parents=True,exist_ok=False)
    env=SurviveDayWrapper(Quarry(seed,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        obs=env.reset()
        for _ in range(45):obs=env.step(env.action_space.no_op())[0]
        with (path/'poses.jsonl').open('w',buffering=1) as f:
            for yaw in range(0,360,30):
                for pitch in (0,-35,-60):
                    s=snapshot(obs)
                    a=env.action_space.no_op()
                    a['camera']=[pitch-s['pitch'],(yaw-s['yaw']+180)%360-180]
                    obs=env.step(a)[0]
                    for _ in range(4):obs=env.step(env.action_space.no_op())[0]
                    name=f'{yaw}_{pitch}.png'
                    Image.fromarray(obs['pov']).save(path/name)
                    s=snapshot(obs)
                    print(json.dumps(dict(name=name,**{k:s[k] for k in ['x','y','z','pitch','yaw','life']})),file=f)
        print(seed,s['life'],flush=True)
    finally:env.close()

if __name__=='__main__':
    ensure_display()
    require_java8()
    for seed in ([7512946] if "--extra" in sys.argv else [3941507,6829134]):capture(Path(sys.argv[1]),seed)
