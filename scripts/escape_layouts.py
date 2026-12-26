"""Evaluation-only layouts. Never import these from a deployable policy."""
import random

from survive_day.constants import EVAL_SEEDS

LANES = ('pit', 'trench', 'corner', 'brush', 'flat', 'sealed')
SPLITS = {'dev': 841000, 'valid': 843000, 'hold': 845000, 'fresh': 847000}


def check_seed(seed):
    if seed in EVAL_SEEDS or 327411 <= seed <= 327415:
        raise ValueError('Reserved map seed')


def layout(lane, variant, group):
    if lane not in LANES or not 0 <= variant < 30:
        raise ValueError((lane, variant))
    seed = SPLITS[group] + LANES.index(lane)*100 + variant
    check_seed(seed)
    rng = random.Random(seed)
    difficulty = variant % 3
    rotation = rng.randrange(4)
    blocks = []

    def put(x, y, z, X, Y, Z, name):
        assert x <= X and y <= Y and z <= Z
        for _ in range(rotation):
            x, z, X, Z = -Z, x, -z, X
        blocks.append([x, y, z, X, Y, Z, name])

    put(-28, 55, -28, 28, 62, 28, 'dirt')
    put(-28, 63, -28, 28, 63, 28, 'grass')
    ring = tuple(SPLITS).index(group)
    width = rng.randint(2, 3)
    if ring:
        width = (4, 3, 5)[ring-1]
    outside = 4
    surface = 64
    if lane in ('pit', 'trench', 'sealed'):
        # All exit steps are one block high. Solid rock elsewhere is two high.
        surface = 66
        along = rng.randint(2, 3) if lane == 'pit' else rng.randint(3, 5)
        across = width if lane == 'pit' else rng.randint(0, 1)
        if ring:
            along = (4+ring if lane == "trench" else (4,5,3)[ring-1])
        put(-28, 64, -28, 28, 65, 28, 'stone')
        put(-across, 64, -along, across, 65, along, 'air')
        if lane != 'sealed':
            if difficulty == 0:
                put(-across, 64, along, across, 64, along, 'stone')
            elif difficulty == 1:
                put(-across, 64, -along, across, 64, -along, 'stone')
            elif lane == 'pit':
                put(across, 64, 0, across, 64, across-1, 'stone')
                put(0, 64, 1, across-1, 66, 1, 'stone')
            else:
                # A shoulder opens three blocks behind the initial heading.
                put(across+1, 65, -along, across+1, 65, -1, 'air')
                put(-across, 66, 0, across, 66, 1, 'stone')
        outside = 0
    elif lane in ('corner', 'brush'):
        mat = 'stone' if lane == 'corner' else 'leaves'
        length = rng.randint(2, 3)
        if ring:
            length = ring+3
        put(-length, 64, 1, length, 66, 1, mat)
        put(-length, 64, -length, -length, 66, 0, mat)
        if difficulty >= 1:
            put(length, 64, -length+1, length, 66, 0, mat)
        if difficulty == 2:
            put(-length+2, 64, -length, length, 66, -length, mat)
            put(-length+1, 66, 0, length-1, 66, 0, mat)
        if lane == 'brush':
            for x in range(-length, length+1, 2):
                put(x, 64, 1, x, 67, 1, 'log')
            put(-length, 67, -1, length, 67, 1, 'leaves')
        outside = length + 1.5
    elif lane == 'flat':
        put(-5-ring, 64, -6, -5-ring, 65, 6, 'stone')
    return dict(task='E1', lane=lane, variant=variant, seed=seed, group=group,
                yaw=(90*rotation + rng.choice([0,0,10,-10]))%360, pose=None,
                blocks=blocks, limit=240, outside=outside, surface=surface,
                kind='negative' if lane in ('flat','sealed') else 'walkable',
                difficulty=difficulty, rotation=rotation, inventory=[])


def task_list(group, arms, lanes=LANES, variants=(0,1,2)):
    for lane in lanes:
        for v in (variants if lane not in ('flat','sealed') else variants[:1]):
            for arm in arms:
                yield dict(layout(lane,v,group), arm=arm)
