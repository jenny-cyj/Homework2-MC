"""Private controlled fixtures only. No imports from this file by the agent.
The archer is equipped during environment setup. Check the first frames to
confirm the bow is present before counting the trial as an armed encounter.
"""
import argparse
from pathlib import Path
import os
import arena
import numpy as np
from arena import Trial,ensure_display,_find_xvfb,InstanceManager,require_java8,cv2

CASES={'close':'pack','ewe':'control','bank':'water','archer':'ranged','empty':'empty'}

class Fixture(Trial):
    def to_xml(self):
        name=self.lane
        self.lane=CASES[name]
        try:xml=super().to_xml()
        finally:self.lane=name
        parts=[]
        def cub(a,b,block):
            parts.append('<DrawCuboid x1="%d" y1="%d" z1="%d" x2="%d" y2="%d" z2="%d" type="%s"/>'%(*a,*b,block))
        if name in ('close','ewe'):
            xml=xml.replace('z="2.5" type=', 'z="1.45" type=')
            cub((0,104,2),(0,106,2),'stone')
        if name=='bank':
            # Exact dry start, approach a pool with sidewalls on tick 21.
            cub((-2,102,-4),(4,103,0),'stone')
            cub((-2,102,1),(-2,104,4),'stone')
            cub((2,102,1),(2,104,4),'stone')
        if name=='archer':
            cub((-6,108,-8),(6,109,15),'stone')
            cub((-6,104,-8),(-6,108,15),'stone')
            cub((6,104,-8),(6,108,15),'stone')
            cub((-6,104,15),(6,108,15),'stone')
            cub((-6,104,-8),(6,108,-8),'stone')
            if not arena.args.shade:cub((-5,105,9),(-5,105,9),'glowstone')
            cub((4,103,5),(4,103,12),'water')
            # Leave the bow arm clear. The target is added only after reset.
            cub((-1,104,8),(1,106,10),'air')
            npc='<DrawEntity x="0.5" y="104" z="9.5" type="Skeleton"/>'
            assert xml.count(npc)==1
            xml=xml.replace(npc,'')
            xml=xml.replace('<HumanLevelCommands/>','<HumanLevelCommands/><ChatCommands/>')
        if arena.args.ready and name in ('close','ewe'):
            kind='Wolf' if name=='close' else 'Sheep'
            entity=f'<DrawEntity x="0.5" y="104" z="1.45" type="{kind}"/>'
            assert xml.count(entity)==1
            xml=xml.replace(entity,'').replace('<HumanLevelCommands/>','<HumanLevelCommands/><ChatCommands/>')
        xml=xml.replace('</DrawingDecorator>',''.join(parts)+'</DrawingDecorator>')
        (arena.folder/'mission.xml').write_text(xml)
        return xml

def equip_fixture(env,scene):
    # MineRL's DrawEntity often creates unarmed skeletons. This one-shot
    # setup command is never installed on official evaluations.
    base=env.unwrapped
    original=base._process_action
    def first(actor,a):
        base._process_action=original
        obj={'archer':'skeleton 0.5 104 6.5 {HandItems:[{id:"minecraft:bow",Count:1b},{}],PersistenceRequired:1b}',
             'close':'wolf 0.5 104 1.45 {Rotation:[180f,0f],NoAI:1b,PersistenceRequired:1b}',
             'ewe':'sheep 0.5 104 1.45 {Rotation:[180f,0f],NoAI:1b,PersistenceRequired:1b}'}[scene]
        if scene=='archer' and arena.args.position!='front':
            spot={'flank':'2.25 104 6.5','distant':'-0.5 104 9.5','near':'0.5 104 1.72'}[arena.args.position]
            obj=obj.replace('0.5 104 6.5',spot)
        if arena.args.mobile and scene in ('close','ewe'):
            obj=obj.replace('NoAI:1b,','')
        if arena.args.mirror and scene in ('close','ewe'):
            obj=obj.replace('0.5 104 1.45','0.41 104 1.62').replace('180f,0f','166f,-29f')
        if arena.args.oblique and scene in ('close','ewe'):
            obj=obj.replace('0.5 104 1.45','0.59 104 1.62').replace('180f,0f','194f,-29f')
        if arena.args.reverse and scene in ('close','ewe'):
            obj=obj.replace('0.5 104 1.45','0.48 104 1.49').replace('180f','188f')
        if arena.args.angled and scene in ('close','ewe'):
            obj=obj.replace('0.5 104 1.45','0.52 104 1.49').replace('180f','172f')
        return original(actor,a)+'\nchat /summon minecraft:'+obj
    base._process_action=first

def after_loading(env,scene):
    original=env.reset
    def loaded():
        obs=original()
        count=0
        required=15 if arena.args.shade else 6
        prev=None
        init=arena.snapshot(obs)
        for t in range(260):
            action=env.action_space.no_op()
            # A motionless client can keep returning sky alone. Refresh the
            # camera only before spawning the target. Return to its exact view.
            if t>=50:
                q=arena.snapshot(obs)
                turn=t%50
                yaw=init['yaw']+(65 if 0<=turn<6 else -65 if 6<=turn<12 else 0)
                delta=(yaw-q['yaw']+180)%360-180
                action['camera']=[init['pitch']-q['pitch'],delta]
            obs,_,done,_=env.step(action)
            im=obs['pov']
            lum=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
            # Reject the initial unrendered sky and wait for geometry.
            texture=float((cv2.absdiff(lum[:,3:],lum[:,:-3])>(0 if arena.args.shade else 4)).mean())
            stable=prev is not None and cv2.absdiff(lum,prev).mean()<1.5
            pose=arena.snapshot(obs)
            aligned=(abs(pose['pitch']-init['pitch'])<.15 and
                     abs((pose['yaw']-init['yaw']+180)%360-180)<.15)
            rendered=texture>.06
            if arena.args.shade:
                # Blue sky with smooth gradients can also pass the texture test.
                neutral=np.ptp(im[::8,::8],axis=2)<10
                rendered=rendered and 6<float(lum.mean())<33 and neutral.mean()>.34
            count=count+1 if aligned and stable and rendered else 0
            prev=lum.copy()
            if t in (35,99,259):
                cv2.imwrite(str(arena.folder/f'loading{t}.jpg'),im[:,:,::-1])
                print("loading",t,lum.mean(),texture,stable,pose['yaw'],pose['pitch'],flush=True)
            if done:raise RuntimeError('episode ended during scene setup')
            if count>=required and t>=35:break
        if count<required:raise RuntimeError('unrendered scene')
        print("ready",scene,t+1,texture,flush=True)
        cv2.imwrite(str(arena.folder/'ready.jpg'),im[:,:,::-1])
        if scene in ('archer','close','ewe'):equip_fixture(env,scene)
        return obs
    env.reset=loaded

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=sorted(CASES))
    p.add_argument('mode',choices=('on','off'))
    p.add_argument('--suite',default='stress')
    p.add_argument('--port',type=int,default=36100)
    p.add_argument('--shade',action='store_true',help='No glowstone. Use with --ready and a separate suite.')
    p.add_argument('--ready',action='store_true',help='Wait for stable RGB before introducing the target. Wolf and sheep in this mode are stationary for geometry checks.')
    p.add_argument('--position',choices=['front','flank','distant','near'],default='front')
    p.add_argument('--low-light',action='store_true')
    p.add_argument('--muzzle',action='store_true')
    p.add_argument('--tilt',action='store_true')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--save-rgb',action='store_true',help='Save each scheduled detector input as an additional lossless PNG.')
    p.add_argument('--focus',action='store_true')
    p.add_argument('--mobile',action='store_true')
    p.add_argument('--mirror',action='store_true')
    p.add_argument('--oblique',action='store_true')
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--angled',action='store_true')
    p.add_argument('--ticks',type=int,default=82)
    args=p.parse_args()
    if args.focus and not args.low_light:p.error('focus requires low-light')
    if args.position!='front' and (not args.shade or args.mode!='on'):
        p.error('offset comparisons require --shade and on')
    if args.low_light and (args.name!='archer' or not args.shade or args.suite=='shade'):p.error('select a separate dark trial')
    if sum((args.reverse,args.angled,args.mirror,args.oblique,args.mobile))>1:p.error('select only one angle')
    if (args.muzzle or args.angled or args.tilt or args.reverse or args.mobile or args.mirror or args.oblique or args.profile) and (not args.ready or args.name not in ('close','ewe') or args.suite in ('ready','shade','stress')):p.error('choose a separate loaded wolf or sheep trial')
    if args.shade and (not args.ready or args.name!='archer' or args.suite in ('stress','ready')):p.error('shade needs an independent loaded archer trial')
    if args.ready and args.suite=='stress':p.error('choose a separate suite for loaded trials')
    if not args.suite.isalnum():p.error("single suite name required")
    arena.args=args
    arena.root=Path(os.environ["B_OUT"]).parent/'arena'/args.suite
    arena.root.mkdir(exist_ok=True,parents=True)
    os.chdir(arena.root)
    require_java8()
    ensure_display(force_new=bool(_find_xvfb()))
    InstanceManager.configure_malmo_base_port(args.port)
    cv2.setNumThreads(1)
    if args.mode=='on':
        import torch,threat
        from candidate import candidate
        torch.set_num_threads(1)
        fast=args.name in ('close','ewe')
        ckpt=None if fast else arena.root.parent.parent/'public/cave_tensors.pt'
        arena.detector=candidate(near=True,muzzle=args.muzzle,tilt=args.tilt,profile=args.profile,focus=args.focus,low_light=args.low_light,cave=ckpt,interval=5,bow=None if fast else 'active')
        threat.Manager=lambda v,**kwargs:v
    arena.env=Fixture(world_seed=7427811,resolution=(512,512)).make()
    try:
        if args.ready:after_loading(arena.env,args.name)
        elif args.name=='archer':equip_fixture(arena.env,args.name)
        arena.run(args.name,args.mode)
    finally:arena.env.close()
if __name__=='__main__':main()
