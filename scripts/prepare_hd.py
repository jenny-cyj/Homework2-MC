"""Validate raw 512px teacher data, creating bounded training shards and an audit."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.features import vector_size, task_of_vectors
from mc_rl.tasks import TASK_INDEX
from mc_rl.macros import MACROS, MACRO_INDEX as A
from scripts.collect_key_demos import atomic_npz
from scripts.collect_hd import write_json, SIZE
from survive_day.constants import EVAL_SEEDS


def select(row, meta):
    y = meta['labels']
    keep = np.ones(len(y), dtype=bool)
    if row['split'] == 'val':
        return keep
    # A failed full sequence may still contain verified successful subskills.
    if not row['success']:
        keep[:] = False
        for i in np.flatnonzero(meta['effects']):
            keep[max(i-24, 0):i+5] = True
        # Keep the approach and pickup even if a full hunger bar prevented eating.
        meat_tick = row.get('milestones', {}).get('meat1')
        if meat_tick is not None:
            keep |= meta['ticks'] <= meat_tick
        life = meta['vec'][:, 0]*20
        after = np.r_[life[1:], row['life']]
        keep &= (after > 0) & (life-after < 3)
    # No repeated waiting tail should dominate the training objective.
    for i in range(2, len(y)):
        if y[i] == A['sneak'] and y[i-1] == y[i-2] == y[i] and i % 32:
            keep[i] = False
    return keep


def check_chunk(d, row, index):
    n = len(d['labels'])
    if not (0 < n <= 64 and all(len(v)==n for v in d.values())):
        raise ValueError('Unaligned rows')
    if d['pov'].shape != (n, SIZE, SIZE, 3) or d['pov'].dtype != np.uint8:
        raise ValueError('Invalid POV')
    if d['vec'].shape != (n,vector_size()) or not np.isfinite(d['vec']).all():
        raise ValueError('Invalid vector')
    if not np.all(task_of_vectors(d['vec']) == TASK_INDEX[row['task']]):
        raise ValueError('Task mismatch')
    if not np.all(d['groups']==row['seed']) or not np.all(d['episode_ids']==index):
        raise ValueError('Episode mismatch')
    y = d['labels']
    if (d['mask'].shape != (n, len(MACROS)) or y.min()<0 or y.max()>=len(MACROS)
            or not d['mask'][np.arange(n), y].all()):
        raise ValueError('Illegal teacher action')
    if not np.array_equal(np.rint(d['vec'][:,11]*24000).astype(int),d['ticks']):
        raise ValueError('Ticks and observations do not match')


def read(path):
    with np.load(path, allow_pickle=False) as src:
        return {k:src[k] for k in src.files}


def select_field(row, meta):
    """Retain useful subgoals, but thin long attack/chop/turn loops on training maps."""
    keep = select(row, meta)
    if row['split'] == 'val':
        return keep
    y = meta['labels']
    # Inventory pickup can occur a few steps after the last hit.
    protected = meta['effects'].copy()
    # A completed survival episode can still contain a failed crafting loop.
    # Keep attempts with inventory/equipment changes. Placement retries are
    # handled separately because they include useful changes of direction.
    recipes = [A[k] for k in ('craft_planks','craft_stick','craft_table','craft_sword',
                               'craft_pickaxe','craft_torch','equip_meat','equip_pickaxe',
                               'equip_sword','eat')]
    keep &= ~np.isin(y,recipes) | protected
    for key, tick in row.get('milestones', {}).items():
        if key.startswith(('meat', 'log', 'coal')):
            j = np.searchsorted(meta['ticks'], tick)
            protected[max(0,j-4):j+1] = True
    if row.get('task') == 'torch' and not row['success']:
        # The early teacher kept trying to replace a broken pickaxe even
        # when the coal and sticks were ready. Do not imitate this suffix.
        ready = np.flatnonzero(meta['mask'][:, A['craft_torch']])
        if len(ready):
            keep[ready[0]:] = False
    repeated = {A[k] for k in ('chop','attack','dig_down','place_table','turn_right_big','turn_left_big')}
    run = 0
    for i, action in enumerate(y):
        run = run + 1 if i and y[i-1] == action else 1
        if action in repeated and run > 5 and run % 8 and not protected[i]:
            keep[i] = False
    return keep


def prepare(root, out, supplements=(), field=False):
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for source in (root, *supplements):
        cfg = json.loads((source/'config.json').read_text())
        rows = json.loads((source/'summary.json').read_text())
        if len(rows) != len(cfg['plan']):
            raise ValueError('Collection not complete')
        for local, (row, spec) in enumerate(zip(rows, cfg['plan'])):
            jobs.append((source, local, row, spec))
    stats = defaultdict(lambda: defaultdict(Counter))
    actions, effects = defaultdict(Counter), defaultdict(Counter)
    seeds = defaultdict(set)
    raw_seeds = defaultdict(set)
    files, episodes = [], []
    hashes = defaultdict(set)
    for index, (source, local, row, (task,seed,budget)) in enumerate(jobs):
        split = 'val' if seed%20==1 else 'train'
        if (row['tag'] != f'{local:03d}_{task}_{seed}' or row['split'] != split
                or seed in EVAL_SEEDS or row['task'] != task or row['seed'] != seed):
            raise ValueError('Plan mismatch or reserved seed')
        raw_seeds[split].add(seed)
        raw = source/'raw'/row['tag']
        tag = f'{index:03d}_{task}_{seed}'
        parts = []
        for f in row['chunks']:
            # Metadata is small, retain it across chunks for failure and idle filtering.
            with np.load(raw/f) as src:
                parts.append({k:src[k] for k in src.files if k!='pov'})
        meta = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        y = meta['labels']
        if (len(y)!=row['samples'] or len(y)!=row['decisions'] or len(y)>budget
                or meta['ticks'][0]!=0 or not (np.diff(meta['ticks'])>0).all()):
            raise ValueError('Incomplete or unordered episode '+row['tag'])
        if Counter(MACROS[i] for i in y)!=row['actions']:
            raise ValueError('Action histogram mismatch')
        if Counter(MACROS[i] for i in y[meta['effects']]) != row['effects']:
            raise ValueError('Effect histogram mismatch')
        keep = select_field(row, meta) if field else select(row, meta)
        if keep.any():
            seeds[split].add(seed)
        start = 0
        for f in row['chunks']:
            src = raw/f
            d = read(src)
            check_chunk(d, row, local)
            use = keep[start:start+len(d['labels'])]
            start += len(use)
            if not use.any():
                continue
            for i in np.flatnonzero(use):
                hashes[split].add(hashlib.blake2b(d['pov'][i],digest_size=16).digest())
            dest = out/(tag+'_'+f)
            if use.all() and local == index:
                if not dest.exists() or not os.path.samefile(src, dest):
                    tmp = dest.with_suffix('.link')
                    if tmp.exists():
                        tmp.unlink()
                    os.link(src, tmp)
                    tmp.replace(dest)
            else:
                d["episode_ids"][:] = index
                atomic_npz(dest,{k:v[use] for k,v in d.items()})
            files.append(dict(file=dest.name, n=int(use.sum()), split=split,
                              sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
        vals = stats[split][task]
        vals.update(episodes=1,success=int(row['success']),raw=len(y),kept=int(keep.sum()))
        actions[split].update(MACROS[i] for i in y[keep])
        effects[split].update(MACROS[i] for i in y[keep & meta['effects']])
        episodes.append(dict(tag=tag, source=str(raw), success=row['success'],raw=len(y),kept=int(keep.sum()),split=split))
        print(row['tag'],len(y),int(keep.sum()),flush=True)
    if raw_seeds['train'] & raw_seeds['val'] or not seeds['train'] or not seeds['val']:
        raise ValueError('Invalid seed split')
    if {p.name for p in out.glob('*.npz')} != {f['file'] for f in files}:
        raise ValueError('Unexpected files in output directory')
    report = dict(field=field, stats=stats, actions=actions,effects=effects, seeds={k:sorted(v) for k,v in seeds.items()},
                  raw_seeds={k:sorted(v) for k,v in raw_seeds.items()},
                  shared_images=len(hashes['train'] & hashes['val']), episodes=episodes, files=files)
    write_json(out/'manifest.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--supplement',type=Path,action='append',default=[])
    p.add_argument('--field',action='store_true')
    args=p.parse_args()
    prepare(args.root,args.out,args.supplement,args.field)
