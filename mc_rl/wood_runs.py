"""Source and checkpoint identity for reproducible Route 4 comparisons."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'runs/route4'
CNN = DATA / 'trunk.pt'
YOLO = DATA / 'yolo_trial/finetune/weights/last.pt'
PREY = DATA / 'hunt/prey_v1/weights/best.pt'
BC = ROOT / 'runs/bc_512/teacher_v2_trial/bc.pt'
VERSIONS = {'prototype': 1, 'control_yolo': 3,
            **{f'control_v{n}': n for n in range(2, 7)}}


def sources(name):
    if name == 'control_mine_hold':
        return sources('control_mine') + [ROOT/'mc_rl/mining_hold.py']
    if name == 'control_mine':
        base = [f for f in sources('control_v6') if f not in (YOLO, ROOT/'mc_rl/yolo_trunk.py')]
        return base + [ROOT/'weights/trunk.torchscript', ROOT/'mc_rl/day_vision.py',
                       ROOT/'mc_rl/mining.py', ROOT/'mc_rl/day_safety.py']
    if name == 'control_day_dry':
        return sources('control_day_grace') + [ROOT/'mc_rl/day_dry.py']
    if name == 'control_day_grace':
        return sources('control_day_terrain') + [ROOT/'mc_rl/day_grace.py']
    if name == 'control_day_terrain':
        return sources('control_day_guard') + [ROOT/'mc_rl/day_terrain.py']
    if name == 'control_day_guard':
        return sources('control_day') + [ROOT/'mc_rl/day_guard.py']
    if name == 'control_day':
        return sources('control_eat') + [ROOT/'mc_rl/day_controller.py']
    if name == 'control_eat':
        return sources('control_hunt_guard') + [ROOT/'mc_rl/forager.py']
    if name == 'control_hunt_guard':
        return sources('control_hunt') + [ROOT/'mc_rl/prey_guard.py']
    if name == 'control_hunt':
        return sources('control_v6') + [PREY, ROOT/'mc_rl/hunter.py']
    if name == 'bc':
        return [BC]
    if name not in VERSIONS:
        raise ValueError(f'Unknown model: {name}')
    version = VERSIONS[name]
    code = ROOT / 'mc_rl'
    files = [YOLO if version >= 5 else CNN, code/'woodland.py']
    for n in range(2, version + 1):
        files.append(code/f'woodland_v{n}.py')
        if n == 3 and name != 'control_v3':
            if version < 5:
                files.append(YOLO)
            files.append(code/'yolo_trunk.py')
    return files


def checksum(name):
    return ':'.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in sources(name))
