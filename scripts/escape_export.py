"""Export private candidate code, training materials and a checksum list for local replays."""
import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import zipfile

BASE='791ead56ae8ee9b918e88e52e7d688f427c620c5'


def git(*args):
    return subprocess.check_output(['git',*args])


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()


def export(out,task,batches,viewer):
    if git('status','--porcelain').strip():
        raise ValueError('Commit source first')
    train_id='e1' if task=='E1B' else task.lower()
    head=git('rev-parse','HEAD').decode().strip()
    tag=f'{task}_{head[:8]}'
    code=out/'code'
    code.mkdir(parents=True,exist_ok=True)
    repo=code/(tag+'_source.zip')
    repo.write_bytes(git('archive','--format=zip','--prefix=project/','HEAD'))
    patch=code/(tag+'.patch')
    patch.write_bytes(git('diff','--binary',BASE,'HEAD'))
    x=io.BytesIO()
    with zipfile.ZipFile(x,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        z.write(patch,patch.name)
        z.writestr('VERSION.txt','Base '+BASE+'\nHead '+head+'\n')
        for p in Path('.').glob('B_*.md'):
            z.write(p,p.as_posix())
            (out/p.name).write_bytes(p.read_bytes())
        for name in ['LICENSE','weights/c3/LICENSE','weights/README_C.md','weights/da2mc/README.md','weights/C_SHA256SUMS']:
            if Path(name).is_file():
                z.write(name,name)
        for p in sorted(Path('runs',train_id+'_train').glob('**/*')):
            if p.is_file():
                z.write(p,p.as_posix())
        for p in sorted(viewer.glob('*')):
            if p.suffix in ('.csv','.md','.json'):
                z.write(p,p.as_posix())
        for b in batches:
            for p in sorted(b.glob('episodes/*/*/spec.json')):
                z.write(p,p.as_posix())
    pack=out/(tag+'_weights_and_results.zip')
    pack.write_bytes(x.getvalue())
    files=[repo,patch,pack]
    records=[digest(f)+'  '+f.relative_to(out).as_posix() for f in files]
    for folder in [Path('runs',train_id+'_train'),viewer]+batches:
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                records.append(digest(p)+'  '+p.as_posix())
            if p.is_symlink() and p.is_dir():
                for q in sorted(p.rglob('*')):
                    if q.is_file():
                        records.append(digest(q)+'  '+q.as_posix())
    (out/(task+'_SHA256SUMS')).write_text('\n'.join(records)+'\n')
    print(head,pack.name,len(records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('task')
    p.add_argument('viewer',type=Path)
    p.add_argument('batches',type=Path,nargs='+')
    a=p.parse_args()
    export(a.out,a.task,a.batches,a.viewer)
