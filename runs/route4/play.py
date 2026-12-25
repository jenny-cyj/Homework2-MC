"""Native MineRL paired development tasks; no privileged observations."""
import json,sys,time
from pathlib import Path
from collections import Counter
import multiprocessing as mp
from multiprocessing.util import Finalize
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.wood_runs import BC, CNN, YOLO, PREY, checksum, sources
from mc_rl.task_env import RECORD_KEYS,TaskEnv,as_batch
from mc_rl.privileged import set_world_seed
from mc_rl.macros import MACRO_INDEX
from mc_rl.render import save_replay,render_replay
from survive_day import make_env,EVAL_SEEDS
from mc_rl.display import ensure_display
from survive_day.survive_specs import require_java8

def factory(seed):
    base=make_env(seed,action_repeat=8,strip_reward=True,resolution=(512,512))
    base.set_seed=lambda new_seed:set_world_seed(base,new_seed)
    return base

detector = None
animals = None

def init():
    global env
    import torch
    torch.set_num_threads(1)
    env=TaskEnv(factory,action_repeat=8,record=True,pov_size=512)
    Finalize(None,env.close,exitpriority=10)

def play(job):
    import torch
    from mc_rl.models import load_checkpoint,to_tensors
    name,task,seed=job
    day = name in ('control_day', 'control_day_guard', 'control_day_terrain', 'control_day_grace','control_day_dry')
    mine = name in ('control_mine', 'control_mine_hold')
    if mine and task != 'torch':
        raise ValueError('control_mine requires torch')
    yolo = YOLO in sources(name)
    folder=D/'p0'/name if name.startswith('control_') else D/name
    folder.mkdir(parents=True,exist_ok=True)
    tag=f'{task}_{seed}'
    dest=folder/(tag+'.json')
    bc=name=='bc'
    path=BC if bc else CNN
    hash_=checksum(name)
    if dest.exists():
        r=json.loads(dest.read_text())
        assert r['sha256']==hash_
        return r
    if bc:
        model=load_checkpoint(path)[0].eval()
    else:
        global detector, animals
        if mine:
            from mc_rl.day_vision import DayVision
            from mc_rl.mining import Mining
            from mc_rl.mining_hold import HoldMining
            controller = HoldMining if name == 'control_mine_hold' else Mining
            agent = controller(DayVision(ROOT/'weights/trunk.torchscript', device='cpu'))
            states = []
        elif yolo:
            from mc_rl.yolo_trunk import YoloTrunk
            from mc_rl.woodland_v3 import WoodlandV3
            if detector is None:
                detector=YoloTrunk(YOLO)
                detector.detect(np.zeros((512,512,3),dtype=np.uint8))
                torch.set_num_threads(1)
            if day or name in ('control_hunt', 'control_hunt_guard', 'control_eat'):
                expected = 'eat' if name == 'control_eat' else 'hunt'
                if not day and task != expected:
                    raise ValueError(f'{name} only supports {expected}')
                from mc_rl.hunter import Hunter
                if animals is None:
                    animals = YoloTrunk(PREY)
                    animals.candidates(np.zeros((512,512,3),dtype=np.uint8))
                    torch.set_num_threads(1)
                from mc_rl.prey_guard import GuardedPrey
                prey = animals if name == 'control_hunt' else GuardedPrey(animals)
                if name == 'control_day_dry':
                    from mc_rl.day_dry import DryDay
                    agent = DryDay(detector, prey, task)
                elif name == 'control_day_grace':
                    from mc_rl.day_grace import GraceDay
                    agent = GraceDay(detector, prey, task)
                elif name == 'control_day_terrain':
                    from mc_rl.day_terrain import TerrainDay
                    agent = TerrainDay(detector, prey, task)
                elif name == 'control_day_guard':
                    from mc_rl.day_guard import GuardedDayController
                    agent = GuardedDayController(detector, prey, task)
                elif name == 'control_day':
                    from mc_rl.day_controller import DayController
                    agent = DayController(detector, prey, task)
                elif name == 'control_eat':
                    from mc_rl.forager import Forager
                    agent = Forager(detector, prey)
                else:
                    agent = Hunter(detector, prey)
            elif name=='control_yolo':
                agent=WoodlandV3(path,task)
                agent.detect=detector.detect
            elif name == 'control_v6':
                from mc_rl.woodland_v6 import WoodlandV6
                agent=WoodlandV6(detector,task)
            elif name == 'control_v5':
                from mc_rl.woodland_v5 import WoodlandV5
                agent=WoodlandV5(detector,task)
            else:
                from mc_rl.woodland_v4 import WoodlandV4
                agent=WoodlandV4(path,task,detector)
        elif name=='control_v3':
            from mc_rl.woodland_v3 import WoodlandV3
            agent=WoodlandV3(path,task)
        elif name=='control_v2':
            from mc_rl.woodland_v2 import WoodlandV2
            agent=WoodlandV2(path,task)
        else:
            from mc_rl.woodland import Woodland
            agent=Woodland(path,task)
    env.record_every=1 if (yolo and task in ('wood','hunt','eat')) or task in ('explore','shelter') else (16 if task=='survive_day' else 2)
    obs=env.reset(task,seed)
    if task == 'shelter':
        record_shelter(env)
    if day:
        states = [day_state(env, 'reset', 'reset', 'reset', [])]
    start=list(env.mem.spawn)
    torch.manual_seed(seed)
    counts=Counter()
    done=False
    begin=time.monotonic()
    print('start',name,tag,start,flush=True)
    meta=[]
    with torch.inference_mode():
        while not done:
            if bc:
                action=int(model.act(to_tensors(as_batch([obs]),'cpu'))[0].item())
            else:
                macro=agent.choose(obs,env.state)
                action=MACRO_INDEX[macro]
                assert obs['mask'][action],(macro,env.state)
                meta.append((env.mem.ticks,macro,agent.phase,agent.target))
                if mine and (env.state['wooden_pickaxe'] or macro == 'craft_pickaxe'):
                    # Keep the pre-decision frame of every mining candidate for visual review.
                    env.record_every = 1
                if task in ('craft', 'tools'):
                    # Keep every recipe attempt, including failed placement and equipment.
                    env.record_every = 1 if agent.phase == 'craft' else 2
                if day:
                    changed = agent.stage != states[-1]['stage']
                    important = changed or macro in ('attack','eat','equip_meat','equip_sword','equip_pickaxe','dig_down','seal_above')
                    env.record_every = 1 if important or agent.stage == 'craft' else (50 if agent.stage == 'inside' else 6)
            obs,_,done,info=env.step(action)
            if mine:
                state = day_state(env, 'mine', agent.phase, macro, info['newly'])
                state.update(candidate=agent.candidate if agent.phase == 'target' else None,
                             reason=agent.reason)
                states.append(state)
                # A terminal controller failure counts as a failed attempt, not a timeout.
                if agent.reason and not done:
                    info['episode'] = env.episode_summary(False)
                    done = True
                if info['newly'] or env.mem.decisions % 25 == 0:
                    print('mine',seed,info['ticks'],agent.phase,macro,agent.reason,info['newly'],
                          [round(state[k],2) for k in ('x','y','z','pitch','yaw','life','cobblestone')],flush=True)
            if day:
                state = day_state(env, agent.stage, agent.phase, macro, info['newly'])
                states.append(state)
                if important or info['newly'] or env.mem.decisions % 100 == 0:
                    print('step',name,tag,state['ticks'],agent.stage,macro,info['newly'],
                          {k:state[k] for k in ('life','food','meat','y','air','placements','depth')},flush=True)
            if task == 'shelter':
                record_shelter(env)
            counts[info['macro']]+=1
            if day:
                continue
            if task == 'eat' and (info['newly'] or env.mem.decisions%50==0 or info['macro'] in ('attack','equip_sword','equip_meat','eat')):
                print('step',name,tag,info['ticks'],info['macro'],info['newly'],
                      {k:env.state[k] for k in ('life','food','saturation','meat','hand')},flush=True)
            elif info['newly'] or env.mem.decisions%50==0 or (task=='hunt' and info['macro'] in ('attack','equip_sword')):
                print('step',name,tag,info['ticks'],info['macro'],info['newly'],env.state['life'],dict(env.tracker.collected),flush=True)
    row=info['episode']
    if mine:
        row['stop_reason'] = agent.reason
        (folder/(tag+'.states')).write_text(json.dumps(states))
    if day:
        (folder/(tag+'.states')).write_text(json.dumps(states))
    if name == 'control_day_dry':
        row['edge_checks'] = agent.edge_checks
    if name in ('control_day_grace','control_day_dry'):
        row['wood_limit'] = agent.WOOD_LIMIT
    if name in ('control_day_terrain','control_day_grace','control_day_dry'):
        row.update(stop_reason=agent.stop_reason, rescues=agent.rescues,
                   bank_count=agent.bank_count, relocations=agent.relocations)
    if name in ('control_day_guard','control_day_terrain','control_day_grace','control_day_dry'):
        row['risk_reason'] = agent.risk_reason
    if day or name in ('control_hunt_guard','control_eat'):
        row['rejected_boxes'] = agent.prey.rejected
    row.update(model=name,sha256=hash_,macro_hist=counts,start=start,seconds=round(time.monotonic()-begin,1))
    print('end',name,tag,row['success'],row['score'],row['survival_steps'],row['collected'],flush=True)
    replay=save_replay(str(folder),tag,dict(frames=np.stack(env.frames),trace=env.trace,episode=row,seed=seed))
    env.frames.clear()
    render_replay(replay)
    if meta: (folder/(tag+'.trace')).write_text(json.dumps(meta))
    dest.write_text(json.dumps(row,indent=2))
    return row

def day_state(env, stage, phase, macro, newly):
    row = {k: env.state[k] for k in RECORD_KEYS + ('air','cobblestone','alive')}
    row.update(stage=stage, phase=phase, macro=macro, newly=list(newly),
               placements=env.mem.sealed, depth=env.tracker.shaft_depth,
               sealed_ticks=env.tracker.sealed_ticks, score=env.tracker.score)
    return row


def record_shelter(env):
    # Diagnostic fields for replay auditing only. No changes to policy inputs.
    env.trace[-1].update(cobblestone=env.state['cobblestone'], air=env.state['air'],
                         placements=env.mem.sealed, sealed_ticks=env.tracker.sealed_ticks,
                         depth=env.tracker.shaft_depth)


if __name__=='__main__':
    require_java8()
    ensure_display()
    m=json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    seeds=list(map(int,sys.argv[4:]))
    assert not set(seeds)&set(EVAL_SEEDS).union(*m['raw_seeds'].values())
    jobs=[(name,t,s) for t in sys.argv[3].split(',') for s in seeds for name in sys.argv[1].split(',')]
    if sys.argv[1] in ('control_mine', 'control_mine_hold') and int(sys.argv[2]) == 1:
        init()
        try:
            for job in jobs:
                play(job)
        finally:
            env.close()
        sys.exit(0)
    with mp.get_context('spawn').Pool(int(sys.argv[2]),initializer=init) as pool:
        for row in pool.imap_unordered(play,jobs): pass
        pool.close()
        pool.join()
