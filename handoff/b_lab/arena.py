"""Controlled stress scenes only. No entity information is passed into the action filter."""
import os,sys,json,argparse,time
from pathlib import Path
sys.path.insert(0,os.environ['B_ROOT'])
from mc_rl.display import ensure_display,_find_xvfb
from mc_rl.features import snapshot
from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
from minerl.env.malmo import InstanceManager
import cv2,numpy as np
cases={"cave":("Creeper",5),"ranged":("Skeleton",9),"gully":("Zombie",8),
       "pack":("Wolf",2),"control":("Sheep",2),"water":("Skeleton",8),"empty":(None,0)}
class Trial(SurviveDayEnvSpec):
    lane='cave'
    def to_xml(self):
        kind,z=cases[self.lane]
        parts=[]
        def cub(x,y,a,X,Y,A,b):
            parts.append(f'<DrawCuboid x1="{x}" y1="{y}" z1="{a}" x2="{X}" y2="{Y}" z2="{A}" type="{b}"/>')
        cub(-22,102,-23,22,103,24,'stone')
        cub(-22,104,-23,22,114,24,'air')
        if self.lane in ('cave','gully','empty'):
            for x in (-4,4): cub(x,104,-1,x,110,14,'stone')
            cub(-4,104,14,4,109,14,'stone')
            if self.lane!='gully':cub(-4,108,1,4,108,14,'stone')
        if self.lane in ('ranged','water','gully'):
            cub(-7,104,1,-2,107,1,'stone')
        # Keep the mob behind a fence until the scripted approach. Avoid contact
        # during asynchronous client initialization. Side walls keep it on camera.
        if kind in ('Creeper','Skeleton','Zombie'):
            for xx in (-1,1):cub(xx,104,z-1,xx,105,z+1,'stone')
            cub(0,104,z+1,0,105,z+1,'stone')
            cub(0,104,z-1,0,104,z-1,'fence')
        if kind in ('Wolf','Sheep'):
            for xx in (-1,1):cub(xx,104,-1,xx,106,z+1,'stone')
            cub(0,104,z+1,0,106,z+1,'stone')
            cub(0,104,-1,0,106,-1,'stone')
        if self.lane=='water':
            cub(-2,101,-4,4,101,4,'stone')
            cub(-1,102,-3,3,103,3,'water')
        if kind in ('Skeleton','Zombie'):cub(-6,109,2,6,109,15,'stone')
        if kind:parts.append(f'<DrawEntity x="0.5" y="104" z="{z+.5}" type="{kind}"/>')
        xml=super().to_xml().replace('<ServerQuitFromTimeUp','<DrawingDecorator>'+''.join(parts)+'</DrawingDecorator><ServerQuitFromTimeUp')
        pitch=24 if self.lane in ('pack','control') else 7
        start=f'<Placement x="0.5" y="104" z="0.5" yaw="0" pitch="{pitch}"/>'
        xml=xml.replace('</AgentStart>',start+'</AgentStart>')
        (folder/'mission.xml').write_text(xml)
        return xml
def stress(t):
    # Identical command stream in each pair, varying only the optional action filter.
    if t<15:return {}
    if t<21:return {"attack":1}
    if t<40:return {"forward":1}
    return {}
def pack(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def run(scene,mode):
    global folder
    folder=root/scene/mode
    if (folder/'summary.json').exists():return
    if (folder/'mission.xml').exists():folder.rename(folder.with_name(mode+'-incomplete-'+str(time.time_ns())))
    folder.mkdir(parents=True,exist_ok=True)
    env.task.lane=scene
    print(time.strftime('%T'),scene,mode,'reset',flush=True)
    obs=env.reset()
    first=snapshot(obs)
    if first["life"]!=20 or any(abs(first[k]-x)>.3 for k,x in zip(("x","z"),(.5,.5))):
        raise RuntimeError("Invalid reset before control")
    agent=None
    if mode=='on':
        from threat import Manager
        agent=Manager(detector,interval=5)
    low=20
    steps=0
    hits=intercepts=vetoes=0
    hp=snapshot(obs)['life']
    with (folder/'trace.jsonl').open('w') as f:
        for t in range(args.ticks):
            state=snapshot(obs)
            rgb=obs['pov']
            cv2.imwrite(str(folder/f'{t:05}.jpg'),rgb[:,:,::-1],[1,85])
            cmd=stress(t)
            actual,trace=agent.step(rgb,state,cmd,"hunt") if agent else (cmd,{})
            if getattr(args,'save_rgb',False) and trace.get('observed'):
                d=folder/'rgb'
                d.mkdir(exist_ok=True)
                if not cv2.imwrite(str(d/f'{t:05}.png'),rgb[:,:,::-1]):
                    raise OSError("could not save an exact detector input")
            if trace.get('takeover'):intercepts+=1
            if cmd.get('attack') and not actual.get('attack'):vetoes+=1
            a=env.action_space.no_op()
            a.update(actual)
            obs,_,done,_=env.step(a)
            steps+=1
            new=snapshot(obs)
            if new['life']<hp:hits+=1
            hp=new['life']
            low=min(low,hp)
            f.write(json.dumps(dict(t=t,hp=state["life"],after=hp,xyz=[state[k] for k in ('x','y','z')],
                       yaw=state['yaw'],pitch=state['pitch'],air=state['air'],requested=cmd,issued=actual,gate=trace),default=pack)+'\n')
            if t%10==0:f.flush()
            if done or hp<=0:break
    result=dict(scene=scene,mode=mode,ticks=steps,hit_ticks=hits,min_hp=low,final_hp=hp,takeovers=intercepts,
                attacks_blocked=vetoes,end_xyz=[new[k] for k in ('x','y','z')])
    if scene=='water' and min(new['y'],state['y']) < 101.9:raise RuntimeError("pool floor not contained")
    print(time.strftime('%T'),result,flush=True)
    (folder/'summary.json').write_text(json.dumps(result,default=pack))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('modes',nargs='+',choices=['off','on'])
    p.add_argument('--ticks',type=int,default=82)
    p.add_argument('--scenes',nargs='+',default=list(cases),choices=list(cases))
    p.add_argument('--port',type=int,default=34100)
    args=p.parse_args()
    root=Path(os.environ["B_OUT"]).parent/'arena'/args.name
    root.mkdir(exist_ok=True,parents=True)
    os.chdir(root)
    require_java8()
    ensure_display(force_new=bool(_find_xvfb()))
    InstanceManager.configure_malmo_base_port(args.port)
    cv2.setNumThreads(1)
    if "on" in args.modes:
        from cave import Cave
        import torch
        torch.set_num_threads(1)
        detector=Cave(root.parent.parent/'public/cave_tensors.pt')
    env=Trial(world_seed=7427811,resolution=(512,512)).make()
    try:
        for scene in args.scenes:
            for mode in args.modes:run(scene,mode)
    finally:env.close()
