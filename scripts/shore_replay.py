"""Recheck labelled banks and the first two decisions of recorded reversals."""
import math

import numpy as np
from PIL import Image

from mc_rl.day_guard import GuardedDayController
from mc_rl.day_lookdown import LookDownDay, ShoreDay
from mc_rl.day_safety import GroundView
from mc_rl.day_vision import DayVision
from mc_rl.forager import water_ahead
from mc_rl.prey_guard import GuardedPrey
from mc_rl.woodland_v4 import angle
from scripts.lookdown_report import BASE, read, read_steps, rebound, save


def pixels(path):
    with Image.open(path) as image:
        return np.asarray(image)


def directions():
    history = BASE/'terrain_b18'
    for row in read(history/'directions.csv'):
        pov = pixels(history/'rgb'/row['file'])
        assert water_ahead(pov), row['file']
        yield dict(file=row['file'], less_water=row['less_water'], original=row['actual'],
                   suggested=GroundView(pov).turn(), note=row['note'])


def action(agent, folder, spawn, row):
    # These uninjured hunt clips lack light telemetry. Assume daylight and
    # no shelter. Do not use this isolated check to score the cave guard.
    keys = 'ticks x y z pitch yaw life air food meat wooden_sword wooden_pickaxe'.split()
    state = {k: float(row[k]) for k in keys}
    assert state['life'] == 20 and state['air'] >= 292 and not state['wooden_sword']
    dx, dz = spawn[0]-state['x'], spawn[2]-state['z']
    home = math.degrees(math.atan2(-dx, dz))
    state.update(dist=math.hypot(dx, dz), home_rel=angle(home-state['yaw']),
                 sealed=0, damage_recent=0, sky=1, light=15)
    return agent.choose({'pov': pixels(folder/f"{int(row['ticks'])}.png")}, state)


def reversals():
    for name, cls in [('v0', ShoreDay), ('v1', LookDownDay)]:
        folder = BASE/'lookdown/hunt2'/name/'193506'
        rows, summary = read_steps(folder)
        for a, b, c in zip(rows, rows[1:], rows[2:]):
            if not rebound(a, b, c):
                continue
            case = dict(version=name, seed=193506, tick=int(a['ticks']))
            for variant, policy in [('original', GuardedDayController), ('new', cls)]:
                # Isolate steering. Both get one proposed navigation stride
                # with no target. The first veto then activates regular travel.
                agent = policy(None, None)
                agent.hunting = True
                agent.avoid = agent.detour = 1
                first = action(agent, folder, summary['spawn'], a)
                case[variant+'_turn'] = first
                # If the first action diverges the next old view is invalid.
                case[variant+'_next'] = (action(agent, folder, summary['spawn'], b)
                                         if first == a['action'] else '')
            assert (case['original_turn'], case['original_next']) == (a['action'], b['action'])
            yield case


def pursuit(root):
    """Replay the unchanged prefix only. Never score frames after a changed action."""
    detector = DayVision(BASE.parents[2]/'weights/prey.torchscript')
    for run, variant, policy in [('shore1', 'shore', ShoreDay), ('shore1', 'v1', LookDownDay),
                                 ('coast1', 'shore', ShoreDay)]:
        folder = root/run/variant/'193506'
        if not (folder/'result.json').exists():
            continue
        rows, summary = read_steps(folder)
        agent = policy(None, GuardedPrey(detector))
        agent.hunting = True
        if run == 'coast1':
            agent.scan_left = 0
            agent.avoid = 24
        result = dict(run=run, policy=policy.__name__, matched=0, first_change='',
                      previous='', new='', pitch='', reason='')
        for i, row in enumerate(rows):
            actual = action(agent, folder, summary['spawn'], row)
            if actual != row['action']:
                result.update(first_change=int(row['ticks']), previous=row['action'],
                              new=actual, pitch=row['pitch'],
                              reason=agent.shore_log.get('source', 'other'))
                break
            result['matched'] = i+1
        yield result


if __name__ == '__main__':
    out = BASE/'lookdown'
    out.mkdir(exist_ok=True)
    save(out/'shore_directions.csv', list(directions()))
    save(out/'shore_reversals.csv', list(reversals()))
    if (out/'shore1/shore/193506/result.json').exists():
        save(out/'shore_pursuit.csv', list(pursuit(out)))
