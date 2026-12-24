"""Serial T4 replay benchmark. Use the SAM 2 experiment environment."""
import argparse
import csv
import gc
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter as clock

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.visual_tracking import MaskStream, network
from mc_rl.navigation_agent import build
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView
from scripts.report_navigation import BASE, check_plan

LANES = ('cow','pig','sheep','chicken')
RUN = BASE/'t4_hunt_v1'


class Graph:
    """Single stream and fixed shapes. Caller consumes outputs before next replay."""
    def __init__(self, fn, sample):
        self.fn = fn  # Captured pointers require the original weights to remain alive.
        self.input = sample.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                fn(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.output = fn(self.input)

    def __call__(self,x):
        if x.shape!=self.input.shape or x.dtype!=self.input.dtype:
            raise ValueError('Unexpected graph input')
        self.input.copy_(x)
        self.graph.replay()
        return self.output


def clips(round_id,count):
    result = {}
    for lane in LANES:
        path = RUN/f'{lane}_{round_id}_T4'
        rows = json.loads((path/'result.json').read_text())['rows']
        result[lane] = []
        for row in rows[:count]:
            with Image.open(path/f"{row['t']}.png") as im:
                frame = np.array(im)
            obs = dict(pov=frame,life_stats={k:row[k] for k in ('life','air','food')},
                inventory={k:row[k] for k in ('wooden_sword','wooden_pickaxe','crafting_table','log')},
                equipped_items={'mainhand':{'type':row['hand']}},
                location_stats=dict(xpos=row['x'],ypos=row['y'],zpos=row['z'],pitch=row['pitch'],
                                    yaw=row['yaw'],can_see_sky=row['sky']))
            result[lane].append((obs,row))
    return result


def snapshot():
    fields = 'temperature.gpu,clocks.sm,power.draw,memory.used'
    return subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],
                                   text=True).strip()


def run_clip(agent,view,clip,timing):
    agent.reset()
    agent._env = view
    agent.hunting = True
    agent.stage = 'hunt'
    agent.scan_left = 0
    for obs,r in clip:
        timing.clear()
        agent.mem.ticks = r['t']
        torch.cuda.synchronize()
        start = clock()
        cmd = agent(obs,view)
        torch.cuda.synchronize()
        total = (clock()-start)*1000
        plan = len(agent.queue)+1
        agent.queue.clear()
        keys = ('forward','attack','jump')
        same = (agent.pending==r['macro'] and agent.phase==r['phase'] and plan==r['planned']
                and all(int(cmd[k])==r[k] for k in keys) and agent.lock==r['lock'])
        yield dict(t=r['t'],total=total,yolo=timing.get('yolo',0.),sam=timing.get('sam',0.),
                   action=agent.pending,phase=agent.phase,plan=plan,match=int(same),
                   camera=json.dumps(np.asarray(cmd['camera']).tolist()))


@torch.inference_mode()
def run(arm,view,data):
    torch.cuda.empty_cache()
    agent = build('T4',device='cpu' if arm=='A' else 'cuda')
    yolo = agent.prey.detector.detector
    sam = network()
    timing = {}
    def timed(fn,name):
        def invoke(*args):
            start = clock()
            out = fn(*args)
            # Both operations return host arrays, synchronising their CUDA work.
            timing[name] = (clock()-start)*1000
            return out
        return invoke
    class TimedMask(MaskStream):
        advance = timed(MaskStream.advance,'sam')
    agent.prey.stream_type = TimedMask
    yolo.candidates = timed(yolo.candidates,'yolo')
    if arm=='C':
        x = torch.zeros((1,3,512,512),device='cuda')
        yolo.model = Graph(yolo.model,x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            sam.forward_image = Graph(sam.forward_image,x)
    list(run_clip(agent,view,data['cow'][:20],timing))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = snapshot()
    rows = []
    for lane,clip in data.items():
        rows.extend(dict(lane=lane,**r) for r in run_clip(agent,view,clip,timing))
    stats = dict(before=before,after=snapshot(),allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if arm=='C':
        del sam.forward_image
    return rows,stats


def summarise(rows):
    out = []
    for arm in 'ABC':
        selection = [r for r in rows if r['arm']==arm]
        if not selection:
            continue
        result = dict(arm=arm,n=len(selection),match=sum(r['match'] for r in selection))
        for field in ('yolo','sam','total'):
            arr = np.array([r[field] for r in selection if r[field]>0])
            result[field+'_n'] = len(arr)
            if not len(arr):
                raise RuntimeError(f"{arm} missing {field} inference")
            for name,ms in zip(('p50','p95','mean'),[*np.percentile(arr,[50,95]),arr.mean()]):
                result[field+'_'+name] = round(float(ms),2)
        result['under100_pct'] = round(100*float((arr<=100).mean()),1)
        result['hz'] = round(1000/arr.mean(),2)
        out.append(result)
    return out


def save(path,rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--round',type=int,default=2)
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--orders',nargs='+',default=['ABC','BCA','CAB'])
    p.add_argument('--out',default='t4_perf')
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    check_plan(RUN)
    data = clips(args.round,args.count)
    dest = BASE/args.out
    dest.mkdir(exist_ok=True)
    env = MockSurviveEnv(action_repeat=1,privileged=False)
    view = AgentEnvView(env)
    rows,stats = [],[]
    try:
        for i,order in enumerate(args.orders):
            for arm in order:
                print('start',i,arm,flush=True)
                segment,gpu = run(arm,view,data)
                stats.append(dict(run=i,arm=arm,**gpu))
                rows.extend(dict(run=i,arm=arm,**r) for r in segment)
                save(dest/'gpu.csv',stats)
                save(dest/'frames.csv',rows)
                save(dest/'summary.csv',summarise(rows))
                print(summarise([dict(r,arm=arm) for r in segment]),gpu,flush=True)
                network.cache_clear()
                gc.collect()
    finally:
        env.close()


if __name__=='__main__':
    main()
