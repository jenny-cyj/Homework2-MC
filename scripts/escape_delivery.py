"""Create a portable handoff of code, actors, training states and evaluation records.
The full local runs/ folder retains every recorded game image.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from scripts.escape_export import git, BASE, digest
from scripts.escape_reuse import reused

VIEWS=['escape','bank_view','e2_view','e3_view','e4_view','e5_view']
BATCHES=['e1_dev01','e1_dev02','e1_dev03','e1_eval','e1_hold','e1_bank','e1_guard',
         'e2_dev','e2_hold','e3_dev','e3_hold','e4_dev','e4_hold','e5_dev','e5_hold','e5_shift']


def handoff(path):
    if git('status','--porcelain').strip():
        raise ValueError('Commit source first')
    head=git('rev-parse','HEAD').decode().strip()
    out=path/'Route4_B_candidates.zip'
    records=[]
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        def add(name,content):
            records.append(hashlib.sha256(content).hexdigest()+'  '+name)
            z.writestr(name,content)

        add('REUSE.json',Path('scripts/escape_reuse.json').read_bytes())
        add('source.zip',git('archive','--format=zip','--prefix=project/','HEAD'))
        add('B.patch',git('diff','--binary',BASE,'HEAD'))
        add('VERSION.txt',f'Base {BASE}\nHead {head}\n'.encode())
        add('commits.txt',git('log','--oneline',BASE+'..HEAD'))
        files=[*Path('.').glob('B_*.md'),Path('LICENSE'),Path('ROUTE4_ESCAPE_TRAINING.md'),
               Path('START_B.md'),Path('runs/terrain.csv'),Path('runs/e5_pilot/events.json')]
        for name in ['weights/c3/LICENSE','weights/README_C.md','weights/da2mc/README.md','weights/C_SHA256SUMS']:
            if Path(name).is_file():
                files.append(Path(name))
        for name in VIEWS:
            files.extend(f for f in Path('runs',name).glob('*')if f.suffix in ('.md','.csv','.json'))
        for i in range(1,6):
            files.extend(p for p in Path('runs',f'e{i}_train').rglob('*')if p.is_file())
        count=0
        ticks=0
        for name in BATCHES:
            for result in Path('runs',name,'episodes').glob('*/*/result.json'):
                for filename in ['spec.json','result.json','trace.jsonl','spawn.json']:
                    p=result.with_name(filename)
                    if p.is_file():
                        files.append(p)
                if not reused(result.parent):
                    count+=1
                    ticks+=json.loads(result.read_text())['ticks']
        for p in sorted(set(files)):
            add(p.as_posix(),p.read_bytes())
        z.writestr('SHA256SUMS','\n'.join(records)+'\n')
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
    (path/'Route4_B_candidates.sha256').write_text(digest(out)+'  '+out.name+'\n')
    print(head,count,ticks,len(records),out.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    handoff(p.parse_args().out)
