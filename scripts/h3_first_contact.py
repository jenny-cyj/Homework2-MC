"""Cold-start H3 on one saved RGB frame per attacking teacher demonstration."""
import csv
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.features import VECTOR_NAMES
from mc_rl.macros import MACROS
from mc_rl.mock_env import MockSurviveEnv
from scripts.aim_trial import build, OUT
from scripts.prepare_pursuit import episodes
from survive_day.eval import AgentEnvView


def first_attack(path):
    for part in sorted(path.glob('*.npz')):
        with np.load(part, allow_pickle=False) as data:
            ids = np.flatnonzero(data['labels'] == MACROS.index('attack'))
            if len(ids):
                i = ids[0]
                return int(data['ticks'][i]), data['pov'][i], data['vec'][i]


def probe(agent, base, frame, vec):
    # Standardize inventory and health. Only the view and pose come from the demo.
    obs = base.reset()
    obs['inventory'].update(wooden_sword=1, wooden_pickaxe=1)
    obs['equipped_items']['mainhand']['type'] = 'wooden_sword'
    obs['pov'] = frame
    start = len(VECTOR_NAMES)
    obs['location_stats'].update(yaw=math.degrees(math.atan2(*vec[start:start+2])),
                                 pitch=float(vec[8])*90)
    agent.reset()
    action = agent(obs, AgentEnvView(base))
    box = agent.target if agent.stage == 'hunt' else None
    return dict(stage=agent.stage, phase=agent.phase, macro=agent.pending,
                strike=int(action['attack']), box=int(bool(box)),
                confidence=round(box[4],3) if box else None,
                bounds=','.join(str(round(512*x)) for x in box[:4]) if box else '')


def gallery(dest, rows):
    cards = []
    for r in rows:
        rect = ''
        if r['bounds']:
            x,y,w,h = map(int, r['bounds'].split(','))
            rect = f'<rect x="{x-w/2}" y="{y-h/2}" width="{w}" height="{h}" fill="none" stroke="yellow" stroke-width="4"/>'
        tag = r['tag']
        cards.append(f'<a href="{tag}.png">{tag} · {r["phase"]}<svg viewBox="0 0 512 512">'
                     f'<image href="{tag}.png" width="512" height="512"/>{rect}'
                     '<path d="M246 256h20M256 246v20" stroke="cyan" stroke-width="4"/></svg></a>')
    page = """<!doctype html><meta charset="utf-8"><title>H3 首步诊断</title>
    <style>body{background:#18212b;color:white;font:14px sans-serif}
    main{display:grid;grid-template-columns:repeat(auto-fill,minmax(183px,1fr));gap:8px}
    a{color:#bbeeff;text-decoration:none}svg{display:block;width:100%}</style>
    每局老师第一次挥击前的画面 · H3 独立做一步 · 黄框为选中目标，青色为中心 · 点击查看原图 · <a href="summary.csv">下载记录</a>
    <main>""" + ''.join(cards) + '</main>'
    (dest/'index.html').write_text(page, encoding='utf-8')


def main():
    torch.set_num_threads(1)
    agent, _ = build('H3')
    base = MockSurviveEnv(action_repeat=1, privileged=False)
    dest = OUT/'first_contact'
    dest.mkdir(exist_ok=True,parents=True)
    rows = []
    start = time.monotonic()
    try:
        for tag, split, path in episodes():
            if tag.split('_')[1] != 'hunt':
                continue
            sample = first_attack(path)
            if sample is None:
                print(tag, 'no teacher attack')
                continue
            tick, frame, vec = sample
            result = probe(agent, base, frame, vec)
            rows.append(dict(tag=tag, split=split, tick=tick, **result))
            Image.fromarray(frame).save(dest/f'{tag}.png')
            print(tag, result)
    finally:
        base.close()
    with (dest/'summary.csv').open('w',newline='') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    gallery(dest, rows)
    print(len(rows), 'frames', sum(r['box'] for r in rows), 'boxes',
          sum(r['strike'] for r in rows), 'swings', round(time.monotonic()-start,1),'seconds')


if __name__ == '__main__':
    main()
