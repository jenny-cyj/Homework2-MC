"""Fixed MineRL locomotion checks. A visible wool block stands in for an animal box."""
import json
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.h3_handoff import (SurviveDayEnvSpec,handlers,SurviveDayWrapper,AgentEnvView,
                                require_java8,ensure_display,snapshot,save_frame,OUT)
from mc_rl.interaction import FeedbackAim
from mc_rl.focus import FocusedAim
from mc_rl.side_path import SidePathAim

DEST=OUT/'h5_course'


class Marker:
    def candidates(self,pov,threshold):
        r,g,b=pov.astype(np.int16).transpose(2,0,1)
        y,x=np.nonzero((r>g+33)&(b>g+28)&(r>70)&(b>70))
        if len(x)<100:
            return []
        return [[float(x.min()+x.max()+1)/1024,float(y.min()+y.max()+1)/1024,
                 float(x.max()-x.min()+1)/512,float(y.max()-y.min()+1)/512,.99]]


class Course(SurviveDayEnvSpec):
    lane='step'

    def create_agent_start(self):
        return [handlers.AgentStartPlacement(.5,64,.5,0,0),
                handlers.SimpleInventoryAgentStart([
                    dict(type='wooden_sword',quantity=1),dict(type='wooden_pickaxe',quantity=1)])]

    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=1000),
                handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(False)]

    def create_server_world_generators(self):
        return [handlers.FlatWorldGenerator(generatorString='1;7,2x3,2;1')]

    def create_server_decorators(self):
        floor='<DrawCuboid x1="-18" y1="63" z1="-18" x2="18" y2="63" z2="18" type="grass"/>'
        z=7
        if self.lane.startswith('step'):
            wall='<DrawCuboid x1="-6" y1="64" z1="1" x2="6" y2="64" z2="9" type="grass"/>'
            y=69
            if self.lane=='step_high':
                y,z=71,4
        else:
            wall=('<DrawBlock x="0" y="64" z="1" type="grass"/>'
                  '<DrawCuboid x1="0" y1="66" z1="0" x2="0" y2="66" z2="1" type="log"/>')
            y=65
            if self.lane=='canopy_near':
                z=5
        return [handlers.DrawingDecorator(floor+wall+
                f'<DrawBlock x="0" y="{y}" z="{z}" type="wool" colour="MAGENTA"/>')]


def run(env,lane,version,controller):
    folder=DEST/(lane+'_'+version)
    folder.mkdir(parents=True,exist_ok=True)
    env.task.lane=lane
    obs=env.reset()
    for _ in range(10):
        cmd=env.action_space.no_op()
        cmd['equip']='wooden_sword'
        obs,_,done,_=env.step(cmd)
    save_frame(folder,0,obs)
    s=snapshot(obs)
    box=Marker().candidates(obs['pov'],.16)
    print(lane,version,[s[k] for k in ('x','y','z','pitch','yaw','hand')],box,flush=True)
    assert s['hand']=='wooden_sword' and abs(s['y']-64)<.1 and abs(s['z']-.5)<.05 and box
    agent=controller(None,Marker())
    view=AgentEnvView(env)
    rows=[]
    for t in range(80):
        deciding=not agent.queue
        action=agent(obs,view)
        if deciding:
            save_frame(folder,t,obs)
            rows.append(dict(t=t,phase=agent.phase,macro=agent.pending,events=agent.feedback,
                             side=int(action['right'])-int(action['left']),target=agent.target,
                             **{k:s[k] for k in ('x','y','z','pitch','yaw','life')}))
        obs,_,done,_=env.step(action)
        s=snapshot(obs)
        passed=s['z']>=2.4 and (not lane.startswith('step') or s['y']>=65)
        if passed or done or agent.phase in ('disengage','stale_lock') or agent.retired:
            break
    save_frame(folder,t+1,obs)
    result=dict(lane=lane,version=version,elapsed=t+1,passed=bool(passed),
                phase=agent.phase,end=[s[k] for k in ('x','y','z','life')])
    print(result,flush=True)
    (folder/'result.json').write_text(json.dumps(dict(result,rows=rows)))


if __name__=='__main__':
    require_java8()
    ensure_display()
    env=SurviveDayWrapper(Course(90410,resolution=(512,512)).make(),action_repeat=1,strip_reward=True)
    try:
        for lane in ('canopy_near','step_high','step','canopy'):
            for version,controller in [('H4',FeedbackAim),('H5',FocusedAim),('H5.1',SidePathAim)]:
                if not (DEST/(lane+'_'+version)/'result.json').exists():
                    run(env,lane,version,controller)
    finally:
        env.close()
