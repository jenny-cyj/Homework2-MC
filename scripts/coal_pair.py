"""Paired development trials. Run a fresh Minecraft process for each arm."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import unified_day
from mc_rl.coal_vision import detect, detect_filtered
from mc_rl.unified import build_unified
from survive_day.constants import EVAL_SEEDS

ARMS = {'base': detect, 'filtered': detect_filtered}


def summarize(dest, seeds):
    result = {}
    for arm in ARMS:
        episodes = []
        for seed in seeds:
            folder = dest / f'{arm}_{seed}'
            info = json.loads((folder/'result.json').read_text())
            assert info['seed'] == seed and info['version'] == 'U1'
            rows = [json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
            mine = [r for r in rows if r['stage'] == 'mine']
            first = info['first']
            episodes.append(dict(seed=seed, spawn=info['spawn'], entered=bool(mine),
                swings=sum(r['macro']=='chop' for r in mine), coal_tick=first.get('coal'),
                torch_tick=first.get('torch'), placed='torch_placed' in first,
                survived=info['completed']))
        got = sum(r['coal_tick'] is not None for r in episodes)
        result[arm] = dict(episodes=episodes, got=got, total=len(seeds), rate=got/len(seeds))
    result['spawn_mismatches'] = [a['seed'] for a,b in zip(result['base']['episodes'],
        result['filtered']['episodes']) if a['spawn'] != b['spawn']]
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dest', type=Path)
    p.add_argument('seeds', nargs='+', type=int)
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or set(a.seeds).intersection(set(EVAL_SEEDS)|set(range(327411,327416))):
        p.error('Duplicate or reserved seed')
    if a.arm:
        seed, = a.seeds
        folder = a.dest/f'{a.arm}_{seed}'
        folder.mkdir(parents=True, exist_ok=False)
        def build(version, device):
            return build_unified(device=device, minerals=ARMS[a.arm])
        with patch.object(unified_day, 'build', build):
            unified_day.run('U1',seed,folder,a.device)
        return
    a.dest.mkdir(parents=True, exist_ok=False)
    for seed in a.seeds:
        for arm in ARMS:
            subprocess.run([sys.executable, __file__, str(a.dest), str(seed),
                            '--arm',arm,'--device',a.device], check=True)
    summary = summarize(a.dest,a.seeds)
    (a.dest/'paired.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__ == '__main__':
    main()
