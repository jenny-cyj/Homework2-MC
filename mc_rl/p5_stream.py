"""Optional per-worker SAM2 streams on one local GPU. Wire data is RGB and numeric JSON."""
import json
import os
from multiprocessing.connection import Client, Listener
from pathlib import Path
import numpy as np
from mc_rl.visual_tracking import MaskStream


class SharedStream:
    def __init__(self,path):
        self.path=path
        self.i=0

    def advance(self,pov,prompt=None):
        with Client(self.path,family='AF_UNIX') as c:
            c.send_bytes(json.dumps([os.getpid(),self.i,prompt]).encode())
            c.send_bytes(np.ascontiguousarray(pov).tobytes())
            pred=json.loads(c.recv_bytes())
        self.i+=1
        return pred


def stream(path=None):
    return SharedStream(path) if path else MaskStream()


def serve(path):
    import torch
    from mc_rl.visual_tracking import network
    torch.set_num_threads(1)
    network()
    sessions={}
    path=Path(path)
    if path.is_socket():
        path.unlink()
    os.umask(0o077)
    with Listener(str(path),family='AF_UNIX',backlog=8) as listener:
        print('READY',flush=True)
        while True:
            with listener.accept() as c:
                pid,i,box=json.loads(c.recv_bytes(4096))
                frame=np.frombuffer(c.recv_bytes(512*512*3),np.uint8).reshape(512,512,3).copy()
                if not i:
                    sessions[pid]=MaskStream()
                m=sessions[pid]
                if m.i!=i:
                    raise RuntimeError('Stream sequence mismatch')
                pred=m.advance(frame,box)
                c.send_bytes(json.dumps(pred).encode())


if __name__=='__main__':
    import sys
    serve(sys.argv[1])
