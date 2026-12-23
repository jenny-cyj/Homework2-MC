"""Reconstruct recorded decisions and swap only the terrain sensor for one decision."""
import argparse
from collections import Counter
import copy
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.graded_agent import GradedAgent, RGBNavigation
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.navigation_agent import build
from scripts.graded_recheck import START
from scripts.hunt_series import key
from scripts.report_hunt_series import write_csv
from scripts.report_navigation import BASE, read, check
from scripts.rgb_hunt import ARM, RUN, schedule
from survive_day.eval import AgentEnvView


def paths(dest, version):
    for c in schedule():
        if version=='N2':
            folder = BASE/'graded_v1'/key(dict(c,version='N2'))
            if read(folder/'result.json')['start']!=START:
                folder = folder.parent/'exact'/folder.name
        else:
            folder = dest/key(c)
        yield folder


class FrameDetector:
    """Do the identical YOLO inference only once for a pair of decisions."""
    def __init__(self, detector):
        self.detector = detector
        self.frame = None

    def candidates(self, frame, threshold):
        if self.frame is not frame or self.threshold!=threshold:
            self.boxes = self.detector.candidates(frame,threshold)
            self.frame, self.threshold = frame, threshold
        return copy.deepcopy(self.boxes)


def controller(version,device):
    agent = build(version,device=device)
    agent.prey.detector.detector = FrameDetector(agent.prey.detector.detector)
    return agent


def decision(agent,obs,view):
    cmd = agent(obs,view)
    out = dict(action=agent.pending,phase=agent.phase,lock=agent.lock,
               risk=agent.nav_log.get('risk'),planned=len(agent.queue)+1,
               released='released' in agent.feedback,
               forward=int(cmd['forward']),attack=int(cmd['attack']),
               jump=int(cmd['jump']),side=int(cmd['right'])-int(cmd['left']))
    # The archived image is from the next decision, after all queued commands.
    agent.queue.clear()
    return out


def replay(folder,agent,view):
    data = read(folder/'result.json')
    check(data['start']==START,folder)
    agent.reset()
    agent._env = view
    agent.hunting = True
    agent.stage = 'hunt'
    agent.scan_left = 0
    for row in data['rows']:
        t = row['t']
        with Image.open(folder/f'{t}.png') as im:
            frame = np.asarray(im)
        obs = dict(pov=frame,life_stats={k:row[k] for k in ('life','air','food')},
                   inventory={k:row[k] for k in ('wooden_sword','wooden_pickaxe','crafting_table','log')},
                   equipped_items={'mainhand':{'type':row['hand']}},
                   location_stats=dict(xpos=row['x'],ypos=row['y'],zpos=row['z'],pitch=row['pitch'],
                                       yaw=row['yaw'],can_see_sky=row['sky']))
        # Both variants have identical tracking and movement. Share the
        # read-only networks, never the controller's lock and motion state.
        shared = (view,agent.vision,agent.prey.detector.detector)
        alt = copy.deepcopy(agent,{id(x):x for x in shared})
        alt.sensor = (RGBNavigation if data['version']=='N2' else GradedAgent).sensor
        before = decision(agent,obs,view)
        check(agent.prev_state['ticks']==t,(folder,t))
        expected = {k:row[k] for k in ('phase','lock','planned','forward','attack','jump','side')}
        expected.update(action=row['macro'],risk=row['nav'].get('risk'),released='released' in row['events'])
        check(before==expected,(folder,t,before,expected))
        after = decision(alt,obs,view)
        yield dict(trial=folder.name,t=t,**before,**{'alt_'+k:v for k,v in after.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default=RUN)
    p.add_argument('--source',choices=['N2',ARM],default='N2')
    p.add_argument('--accelerate',action='store_true',
                   help='Use CUDA for offline replay only. Retry on CPU if source commands differ.')
    p.add_argument('--follow',action='store_true',help='Wait for new live trials as they finish')
    args = p.parse_args()
    torch.set_num_threads(1)
    dest = BASE/args.run
    env = MockSurviveEnv(action_repeat=1,privileged=False)
    view = AgentEnvView(env)
    gpu = args.accelerate and torch.cuda.is_available()
    agent = controller(args.source,'cuda' if gpu else 'cpu')
    cpu = None
    rows = []
    try:
        pending = list(paths(dest,args.source))
        deadline = time.monotonic()+1800
        while pending:
            if args.follow:
                folder = next((f for f in pending if (f/'result.json').exists()),None)
                if folder is None:
                    if time.monotonic()>deadline:
                        raise TimeoutError(pending)
                    time.sleep(3)
                    continue
            else:
                folder = pending[0]
            pending.remove(folder)
            try:
                segment = list(replay(folder,agent,view))
            except ValueError:
                if not gpu:
                    raise
                print('Reproducing on CPU',folder.name,flush=True)
                if cpu is None:
                    cpu = controller(args.source,'cpu')
                segment = list(replay(folder,cpu,view))
            rows.extend(segment)
            print(folder.name,len(rows),flush=True)
    finally:
        env.close()
    write_csv(dest/('replay_'+args.source+'.csv'),rows)
    print(Counter((r['risk'],r['alt_risk']) for r in rows))
    for r in rows:
        if r['released']!=r['alt_released'] or (r['risk'] and r['released']):
            print(r)


if __name__=='__main__':
    main()
