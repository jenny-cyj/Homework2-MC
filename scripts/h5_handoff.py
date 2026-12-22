"""Same armed teacher approach as H4. Only the student's time budget is adaptive."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import h3_handoff as drill
from scripts.h4_handoff import DEST as BASE, digest
from mc_rl.day_vision import DayVision
from mc_rl.prey_guard import GuardedPrey
from mc_rl.focus import FocusedAim
from mc_rl.features import snapshot
from survive_day.eval import AgentEnvView

DEST = drill.OUT/'handoff_h5'
BASE_LIMIT, EXTRA, MAX_LIMIT = drill.LIMIT, 100, 1200
LOCKED = ('strike','cooldown','track','close_in')


def extension(rows, t, status):
    """Decide at the deadline, using only information already seen by the student."""
    last = rows[-1]
    if t >= MAX_LIMIT:
        return 'cap'
    if (status['life'] <= 10 or status['air'] < 292 or status['food'] <= 10
            or last['hazard'] or last['stage'] != 'hunt' or status['life'] < last['life']):
        return 'unsafe'
    recent = [r for r in rows if t-EXTRA <= r['t'] < t]
    if any(r['hazard'] or r['life']>status['life'] for r in recent if t-r['t'] <= 16):
        return 'unsafe'
    if last['phase'] == 'seek_drop':
        return 'pickup'
    if any('red_flash' in r['events'] and t-r['t']<=32 and r['lock']==last['lock']
           for r in recent if last['lock'] is not None):
        return 'impact'
    if last['phase'] not in LOCKED or not last['target'] or t-last['t']>2:
        return 'lost'
    if t == BASE_LIMIT:
        return 'visible'
    # Subsequent extensions require a fresh swing or appreciable approach.
    same = [r for r in recent if r['lock']==last['lock'] and r['target']]
    if any(r['strike'] for r in same):
        return 'swing'
    if same and max(last['target'][2:4]) >= 1.20*max(same[0]['target'][2:4]):
        return 'closer'
    return 'stalled'


GRANT = ('visible','pickup','impact','swing','closer')


def student(world,raw,agent,folder):
    world.action_repeat = 1
    view = AgentEnvView(world)
    obs = drill.public(raw)
    initial = snapshot(obs)
    assert initial['meat']==0 and initial['hand']=='wooden_sword' and initial['wooden_pickaxe']
    offset, low = world.steps, initial['life']
    rows, attacks, checkpoints = [], [], []
    held = False
    deadline = BASE_LIMIT
    for t in range(MAX_LIMIT):
        deciding = t==0 or not agent.queue
        action = agent(obs,view)
        strike = bool(action['attack']) and not held
        held = bool(action['attack'])
        if strike:
            assert deciding and agent.phase=='strike' and agent.target
            assert not attacks or t-attacks[-1]>=16
            attacks.append(t)
        if deciding:
            assert agent.prev_state['ticks']==t
            drill.save_frame(folder,t,obs)
            s = snapshot(obs)
            rows.append(dict(t=t,stage=agent.stage,phase=agent.phase,macro=agent.pending,
                             target=agent.target if agent.stage=='hunt' else None,
                             hazard=agent.hazard,strike=strike,planned=len(agent.queue)+1,
                             forward=bool(action['forward']),camera=action['camera'].tolist(),
                             side=int(action['right'])-int(action['left']),jump=bool(action['jump']),
                             events=agent.feedback,lock=agent.lock,
                             **{k:s[k] for k in ('x','y','z','pitch','yaw','life','hand','meat','air')}))
            if strike or t%200==0:
                print(folder.name,'H5',t,agent.phase,agent.lock,flush=True)
        raw,_,done,info = world.step(action)
        obs = drill.public(raw)
        elapsed = t+1
        assert info['survival_steps']==offset+elapsed
        s = snapshot(obs)
        low = min(low,s['life'])
        if s['meat'] or done or agent.retired:
            break
        if elapsed == deadline:
            why = extension(rows,elapsed,s)
            checkpoints.append(dict(t=elapsed,reason=why,granted=why in GRANT,
                                    life=s['life'],air=s['air'],food=s['food']))
            print(folder.name,'deadline',elapsed,why,flush=True)
            drill.save_frame(folder,elapsed,obs)
            if why not in GRANT:
                break
            deadline += EXTRA
    drill.save_frame(folder,elapsed,obs)
    stop = ('meat' if s['meat'] else 'death' if not info['alive'] else 'done' if done
            else agent.risk_reason or ('retired' if agent.retired else 'budget'))
    return dict(rows=rows,attacks=attacks,stop=stop,elapsed=elapsed,meat=s['meat'],
                meat600=s['meat'] if elapsed<=BASE_LIMIT else 0,checkpoints=checkpoints,
                min_hp=low,final_hp=s['life'],initial_hp=initial['life'])


def freeze():
    control=json.loads((BASE/'plan.json').read_text())
    assert (control['seeds'],control['search'],control['limit'])==(drill.SEEDS,drill.SEARCH,BASE_LIMIT)
    assert not set(drill.SEEDS).intersection(drill.EVAL_SEEDS)
    files=control['files'].copy()
    for name,expected in files.items():
        if digest(ROOT/name)!=expected:
            raise RuntimeError('Frozen H4 changed: '+name)
    for name in ('mc_rl/focus.py','scripts/h5_handoff.py'):
        files[name]=digest(ROOT/name)
    baseline={str(k):digest(BASE/str(k)/'result.json') for k in drill.SEEDS}
    plan=dict(seeds=drill.SEEDS,search=drill.SEARCH,version='H5',files=files,baseline=baseline,
              base_limit=BASE_LIMIT,increment=EXTRA,limit=MAX_LIMIT,
              primary='inventory meat by tick 600',secondary='inventory meat by adaptive stop',
              attempts='one complete result per seed')
    DEST.mkdir(exist_ok=True)
    path=DEST/'plan.json'
    if not path.exists():
        with path.open('x') as f:
            json.dump(plan,f,indent=2)
    if plan!=json.loads(path.read_text()):
        raise RuntimeError('H5 plan changed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('seeds',type=int,nargs='*')
    args=parser.parse_args()
    freeze()
    if args.freeze:
        return
    if not set(args.seeds)<=set(drill.SEEDS):
        parser.error('Seed outside preselected development list')
    todo=[s for s in args.seeds or drill.SEEDS if not (DEST/str(s)/'result.json').exists()]
    if not todo:
        return
    drill.torch.set_num_threads(1)
    drill.require_java8()
    drill.ensure_display()
    agent=FocusedAim(DayVision(ROOT/'weights/trunk.torchscript'),
                     GuardedPrey(DayVision(ROOT/'weights/prey.torchscript')))
    env=drill.Approach(drill.make_world,action_repeat=8,pov_size=512)
    # Keep the archived H3/H4 guide and all its eligibility checks byte-identical.
    original=drill.DEST,drill.student
    try:
        drill.DEST,drill.student=DEST,student
        for seed in todo:
            agent.reset()
            drill.run(env,agent,seed)
    finally:
        drill.DEST,drill.student=original
        env.close()


if __name__=='__main__':
    main()
