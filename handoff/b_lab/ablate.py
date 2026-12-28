"""External launcher for the frozen U3-C package. No edits to the package or evaluator."""
import os, sys, time, json, subprocess, shutil, fcntl
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["B_ROOT"]).resolve()
OUT=Path(os.environ["B_OUT"]).resolve()
sys.path.insert(0,str(ROOT))
from variants import ARMS, build, verify_factories
from run10 import save, verify, configure
from parallel10 import stamp, update, completed, check_build
from survive_day.constants import EVAL_SEEDS
SEEDS=list(EVAL_SEEDS)
configure()
def log(*args):
    print(datetime.now().isoformat(timespec="seconds"),*args,flush=True)
def manifest(arm):
    return dict(arm=arm, switches=asdict(ARMS[arm]), base=stamp(ROOT/"SHA256SUMS"),
        build=json.loads((ROOT/"BUILD.json").read_text())["source"], seeds=SEEDS,
        pov_size=[512,512], action_repeat=1, recording=True,
        protocol="v1.2.0_fixed_seeds_separate_calls",
        source={f:stamp(HERE/f) for f in ("variants.py","ablate.py","env.sh")})
def check():
    assert stamp(ROOT/"SHA256SUMS")=="9e93cd821f39ee6b08fd532be6de98421777df85e628570cee1914a3df421956"
    check_build(verify(ROOT))
def worker(arm,i,d,slot):
    assert manifest(arm)==json.loads((d.parent/"run.json").read_text())
    from mc_rl.display import ensure_display, _find_xvfb
    from minerl.env.malmo import InstanceManager
    from survive_day.eval import evaluate, agent_pov_size
    from record10 import Observer
    import torch, cv2
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    InstanceManager.configure_malmo_base_port(11000+slot*5000)
    ensure_display(force_new=bool(_find_xvfb()))
    flags=ARMS[arm]
    def guard(event,args):
        if event!="open" or not isinstance(args[0],str):
            return
        name=Path(args[0]).name
        if name.endswith((".pt",".pth",".torchscript",".npz",".onnx",".safetensors")):
            if arm=="Heuristic" or name in {"p6.pt","p7.pt"}:
                raise RuntimeError("Unexpected learned artifact: "+name)
    sys.addaudithook(guard)
    a=build(flags)
    assert agent_pov_size(a)==(512,512) and a.action_repeat==1
    if flags.vision: a.vision_log_dir=d
    start=time.monotonic()
    try:
        with (d/"control_trace.jsonl").open("x") as trace,(d/"rows.jsonl").open("x") as stream:
            observer=Observer(a,d,stream)
            observer.control=trace
            result=evaluate(observer,seeds=(SEEDS[i],))
            episode,=result["episodes"]
            assert result["seeds"]==[SEEDS[i]] and episode["seed"]==SEEDS[i]
            assert result["pov_size"]==[512,512]
        save(d/"completed.json",dict(slug=d.name, episode=episode,events=observer.events,
             elapsed_seconds=round(time.monotonic()-start),run=stamp(d.parent/"run.json")))
        observer.publish(episode)
        log("FINISH",arm,episode)
    finally:
        a.close()

def pool():
    check()
    OUT.mkdir(exist_ok=True,parents=True)
    lock=(OUT/"pool.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[]
    for arm in ("Rule","Heuristic"):
        base=OUT/arm
        base.mkdir(exist_ok=True)
        meta=base/"run.json"
        if not meta.exists():save(meta,manifest(arm))
        assert manifest(arm)==json.loads(meta.read_text())
        done=update(base,SEEDS,True)
        for i,s in enumerate(SEEDS):
            if not any(r["episode"]["seed"]==s for r in done):
                jobs.append((i,arm))
    jobs.sort(key=lambda v:(v[0],v[1]!="Rule"))
    children={}
    attempts={}
    next_start=0
    while jobs or children:
        for slot,(p,i,arm,d) in list(children.items()):
            if p.poll() is None:continue
            del children[slot]
            if (d/"completed.json").exists():
                update(d.parent,SEEDS,True)
                log("FINISH",arm,SEEDS[i],p.returncode)
            else:
                log("FAILED",arm,SEEDS[i],p.returncode,d.name)
                if attempts[i,arm]<2:jobs.append((i,arm))
        cap=min(4,max(1,int((OUT/"slots").read_text()))) if (OUT/"slots").exists() else 1
        avail=int(next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")).split()[1])//1024
        if jobs and len(children)<cap and time.monotonic()>=next_start and avail>3350 and min(shutil.disk_usage(p).free for p in ("/mnt/c",OUT))>900*1048576:
            slot=next(s for s in range(4) if s not in children)
            i,arm=jobs.pop(0)
            d=OUT/arm/f"game_{i+1:02d}_{SEEDS[i]}_{time.time_ns()}"
            d.mkdir()
            attempts[i,arm]=attempts.get((i,arm),0)+1
            with (d/"client.log").open("x") as out:
                p=subprocess.Popen([sys.executable,"-B","-u",str(HERE/"ablate.py"),arm,str(i),str(d),str(slot)],
                    stderr=subprocess.STDOUT,stdout=out,pass_fds=(lock.fileno(),))
            children[slot]=(p,i,arm,d)
            log("START",arm,SEEDS[i],slot,p.pid,avail)
            next_start=time.monotonic()+16
        time.sleep(3)
    log("END",[(a,len(completed(OUT/a,SEEDS))) for a in ("Rule","Heuristic")])

if __name__=="__main__":
    if len(sys.argv)==1:pool()
    elif sys.argv[1]=="check":
        check()
        verify_factories()
    else:worker(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
