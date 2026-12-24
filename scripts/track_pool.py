"""Run T4 clients with one GPU model and independent per-client mask histories."""
import argparse
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DEST = ROOT/'runs/route4/nav/t4_hunt_v1'


def client(worker, pipe):
    log = DEST/f'{worker}.log'
    with log.open('a',buffering=1) as f:
        os.dup2(f.fileno(),1)
        os.dup2(f.fileno(),2)
        try:
            from mc_rl.visual_tracking import MaskPrey
            from scripts import rgb_hunt

            class RemoteStream:
                def advance(self,pov,prompt=None):
                    pipe.send((pov,prompt))
                    return pipe.recv()

            MaskPrey.stream_type = RemoteStream
            sys.argv = ['scripts/rgb_hunt.py',str(worker),'--version','T4']
            rgb_hunt.main()
        except Exception:
            traceback.print_exc()
            raise
        finally:
            pipe.close()


def run(workers):
    from mc_rl.visual_tracking import MaskStream,network
    import torch
    torch.set_num_threads(1)
    network()
    ctx = mp.get_context('spawn')
    DEST.mkdir(exist_ok=True)
    processes = {}
    streams = {}
    for worker in workers:
        local,remote = ctx.Pipe()
        process = ctx.Process(target=client,args=(worker,remote))
        process.start()
        remote.close()
        processes[local] = (worker,process)
        streams[local] = None
        # Avoid simultaneous MineRL display and Java port allocation.
        if len(processes)<len(workers):
            time.sleep(6)
    failures = []
    while streams:
        for conn in wait(list(streams)):
            try:
                pov,prompt = conn.recv()
                if prompt is not None:
                    streams[conn] = MaskStream()
                conn.send(streams[conn].advance(pov,prompt))
            except (EOFError, BrokenPipeError, ConnectionResetError):
                streams.pop(conn)
                conn.close()
                worker,p = processes[conn]
                p.join()
                (DEST/f'{worker}.exit').write_text(str(p.exitcode)+'\n')
                if p.exitcode:
                    failures.append(worker)
    if failures:
        raise RuntimeError(f'Check workers {failures}')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workers',type=int,nargs='+',choices=range(4))
    workers = parser.parse_args().workers
    if len(set(workers))!=len(workers):
        parser.error('Duplicate worker')
    run(workers)
