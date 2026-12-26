"""Retry blank or already hit E5 spawns before any player input. Never rerun a timeout or replace an observed loss."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def recover(root,limit=2):
    pending=list((root/'queue').glob('*.json'))+list(root.glob('worker*.job'))
    seen=set()
    for path in sorted((root/'log').glob('*.failed')):
        raw=path.read_bytes()
        if raw in seen:
            continue
        seen.add(raw)
        temp=path.with_suffix('.incomplete')
        j=json.loads(raw)
        tag=f"{j['group']}_{j['lane']}_{j['variant']}_{j['arm']}"
        dest=root/'episodes'/j['group']/f"{j['lane']}_{j['variant']}_{j['arm']}"
        if dest.exists() or not (temp/'start.png').is_file() or (temp/'trace.jsonl').exists():
            continue
        if any(p.exists() and p.read_bytes()==raw for p in pending):
            continue
        texture=abs(np.diff(np.array(Image.open(temp/'start.png'),float)[308:470],axis=1)).mean()
        count=sum(p.read_bytes()==raw for p in (root/'log').glob('*.failed'))
        file=temp/'spawn.json'
        early=(j['task']=='E5' and file.exists() and json.loads(file.read_text())['start']['life']<20)
        if (not early and texture>=.19) or count>limit:
            print('Manual review',tag,texture)
            continue
        retry=root/'queue'/f'00retry{count}_{tag}.json'
        shutil.copyfile(path,retry.with_suffix('.part'))
        retry.with_suffix('.part').rename(retry)
        print('Already hit' if early else 'Blank reset',tag,texture,'retry',count)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    recover(p.parse_args().root)
