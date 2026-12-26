"""Bound parallelism across this pool and other local Java clients on this WSL distro."""
import argparse
import os
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time


def resources():
    java=0
    for p in Path('/proc').glob('[0-9]*/comm'):
        try:
            java+=int(p.read_text().strip()=='java')
        except (PermissionError,FileNotFoundError,ProcessLookupError):
            pass
    data={s.split(':')[0]:int(s.split()[1])//1024 for s in Path('/proc/meminfo').read_text().splitlines()
          if s.split(':')[0] in ('MemAvailable','SwapFree','SwapTotal')}
    return java,data['MemAvailable'],data['SwapTotal']-data['SwapFree']


@contextmanager
def slot_guard(lock_file=None):
    """Serialize admission. A Python worker may take many seconds to spawn Java."""
    path=lock_file or Path.home()/'.route4-escape-clients.lock'
    with path.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        lock.seek(0)
        entries=json.loads(lock.read() or '{}')
        live={pid:t for pid,t in entries.items() if Path('/proc',pid).exists()
              and 0<=time.monotonic()-t<45}
        try:
            yield live
        finally:
            lock.seek(0)
            lock.truncate()
            json.dump(live,lock)
            lock.flush()


def run(args):
    root=args.root
    from scripts.escape_recover import recover
    live={}
    cooldown=0
    count=0
    last=time.time()
    exhausted=False
    while True:
        for idx,(p,f) in list(live.items()):
            if p.poll() is not None:
                print(time.ctime(),'exit',idx,p.returncode,flush=True)
                if p.returncode!=0:
                    recover(root)
                f.close()
                del live[idx]
                cooldown=max(cooldown,time.time()+3)
        waiting=len(list((root/'queue').glob('*.json')))
        close=exhausted or (root/'stop').exists()
        if waiting and not close:
            last=time.time()
        if not live and (close or time.time()-last>=args.idle):
            if exhausted:
                raise RuntimeError('Repeated exits, check unfinished orders')
            return
        if not close and waiting and len(live)<args.workers and time.time()>=cooldown:
            with slot_guard() as pending:
                j,mem,swap=resources()
                if j+len(pending)<args.total and mem>=args.free and swap<1024 and os.statvfs(root).f_bavail*os.statvfs(root).f_frsize>1_500_000_000:
                    count+=1
                    if count>args.restarts+args.workers:
                        exhausted=True
                        continue
                    idx=next(i for i in range(args.first_id,100) if i not in live and not (root/f'worker{i}.job').exists())
                    print(time.ctime(),'launch',idx,'existing_java',j,'mem',mem,'swap',swap,'queue',waiting,flush=True)
                    f=(root/'log'/f'client{idx}.log').open('a')
                    cmd=[sys.executable,'-u','-m','scripts.escape_course','worker',str(root),
                         '--id',str(idx),'--idle',str(min(args.idle,80))]
                    live[idx]=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT),f
                    pending[str(live[idx][0].pid)]=time.monotonic()
                    cooldown=time.time()+22
        time.sleep(2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--first-id',type=int,default=1)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--total',type=int,default=3)
    p.add_argument('--free',type=int,default=5600)
    p.add_argument('--idle',type=int,default=120)
    p.add_argument('--restarts',type=int,default=12)
    run(p.parse_args())
