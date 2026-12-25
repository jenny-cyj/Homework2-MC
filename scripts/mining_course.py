"""Controlled torch drill. Real Minecraft, fixed flat terrain, no starting items."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.navigation_course import NavCourse, cuboid, handlers, SurviveDayWrapper, SEED
from mc_rl.display import ensure_display
from mc_rl.day_vision import DayVision
from mc_rl.macros import MACRO_INDEX
from mc_rl.mining import Mining
from mc_rl.mining_hold import HoldMining
from mc_rl.render import render_replay, save_replay
from mc_rl.task_env import TaskEnv
from survive_day.survive_specs import require_java8

ROOT = Path(__file__).resolve().parents[1]


class MiningCourse(NavCourse):
    lane = 'wood'
    scene = 'wall'

    def create_server_decorators(self):
        blocks = cuboid(-22,52,-22,22,62,22,'stone') + cuboid(-22,63,-22,22,63,22,'grass')
        blocks += cuboid(0,64,4,0,69,4,'log')
        if self.scene == 'wall':
            blocks += cuboid(-5,64,7,5,67,9,'stone') + cuboid(-1,65,7,1,65,7,'coal_ore')
        elif self.scene == 'buried':
            blocks += cuboid(-6,60,-4,6,60,12,'coal_ore')
        else:
            raise ValueError(self.scene)
        return [handlers.DrawingDecorator(blocks)]


def run(env, folder, scene, agent):
    env.base.task.scene = scene
    states = []
    agent.reset()
    obs = env.reset('torch', SEED)
    print('start', scene, env.mem.spawn, flush=True)
    while True:
        macro = agent.choose(obs, env.state)
        assert obs['mask'][MACRO_INDEX[macro]]
        obs, _, done, info = env.step(MACRO_INDEX[macro])
        states.append(dict(ticks=info['ticks'], phase=agent.phase, macro=macro,
                           candidate=agent.candidate if agent.phase == 'target' else None,
                           newly=info['newly'],
                           **{k:env.state[k] for k in ('x','y','z','pitch','yaw','life','coal','cobblestone','torch')}))
        if info['newly'] or env.mem.decisions % 10 == 0 or agent.phase in ('collect', 'target', 'finish_cut'):
            print(scene, info['ticks'], info['newly'], agent.phase, macro,
                  [round(env.state[k],2) for k in ('x','y','z','pitch','yaw','life')],flush=True)
        if done or info['ticks'] >= 3200 or agent.reason:
            break
    row = info.get('episode') or env.episode_summary(not env.state['alive'] or env.state['life'] <= 0)
    row.update(scene=scene, model=type(agent).__name__, controlled=True, limit=3200, reason=agent.reason)
    (folder/(scene+'.states')).write_text(json.dumps(states))
    path = save_replay(str(folder), scene, dict(frames=np.stack(env.frames),
                       trace=env.trace, episode=row, seed=SEED))
    render_replay(path)
    (folder/(scene+'.json')).write_text(json.dumps(row, indent=2))
    print(scene, row['milestones'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--hold', action='store_true')
    parser.add_argument('--scenes', nargs='+', choices=('wall','buried'), default=['wall','buried'])
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    require_java8()
    ensure_display()
    controller = HoldMining if args.hold else Mining
    agent = controller(DayVision(ROOT/'weights/trunk.torchscript', device='cpu'))
    base = SurviveDayWrapper(MiningCourse(SEED,resolution=(512,512)).make(),
                             action_repeat=8,strip_reward=True)
    env = TaskEnv(lambda seed: base, action_repeat=8, record=True, pov_size=512)
    env._ensure_base(SEED)
    try:
        for scene in args.scenes:
            run(env, args.folder, scene, agent)
    finally:
        env.close()


if __name__ == '__main__':
    main()
