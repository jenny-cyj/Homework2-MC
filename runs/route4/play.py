"""Native MineRL paired development tasks; no privileged observations."""
import hashlib,json,sys,time,os
from pathlib import Path
from collections import Counter
import multiprocessing as mp
from multiprocessing.util import Finalize
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.task_env import TaskEnv,as_batch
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
    folder=D/name
    folder.mkdir(exist_ok=True)
    tag=f'{task}_{seed}'
    dest=folder/(tag+'.json')
    bc=name=='bc'
    path=ROOT/'runs/bc_512/teacher_v2_trial/bc.pt' if bc else D/'trunk.pt'
    hash_=hashlib.sha256(path.read_bytes()).hexdigest()
    if not bc: hash_+=':'+hashlib.sha256((ROOT/'mc_rl/woodland.py').read_bytes()).hexdigest()
    if dest.exists():
        r=json.loads(dest.read_text())
        assert r['sha256']==hash_
        return r
    if bc:
        model=load_checkpoint(path)[0].eval()
    else:
        from mc_rl.woodland import Woodland
        agent=Woodland(path,task)
    env.record_every=16 if task=='survive_day' else 2
    obs=env.reset(task,seed)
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
            obs,_,done,info=env.step(action)
            counts[info['macro']]+=1
            if info['newly'] or env.mem.decisions%100==0:
                print('step',name,tag,info['ticks'],info['macro'],info['newly'],env.state['life'],dict(env.tracker.collected),flush=True)
    row=info['episode']
    row.update(model=name,sha256=hash_,macro_hist=counts,start=start,seconds=round(time.monotonic()-begin,1))
    print('end',name,tag,row['success'],row['score'],row['survival_steps'],row['collected'],flush=True)
    replay=save_replay(str(folder),tag,dict(frames=np.stack(env.frames),trace=env.trace,episode=row,seed=seed))
    env.frames.clear()
    render_replay(replay)
    if meta: (folder/(tag+'.trace')).write_text(json.dumps(meta))
    dest.write_text(json.dumps(row,indent=2))
    return row

if __name__=='__main__':
    require_java8()
    ensure_display()
    m=json.loads((ROOT/'runs/teacher_v2/ready/manifest.json').read_text())
    seeds=list(map(int,sys.argv[4:]))
    assert not set(seeds)&set(EVAL_SEEDS).union(*m['raw_seeds'].values())
    jobs=[(sys.argv[1],t,s) for t in sys.argv[3].split(',') for s in seeds]
    with mp.get_context('spawn').Pool(int(sys.argv[2]),initializer=init) as pool:
        for row in pool.imap_unordered(play,jobs): pass
        pool.close()
        pool.join()
