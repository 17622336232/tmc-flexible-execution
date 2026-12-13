"""Room-only camera timing for first visit versus later revisits. No model or labels."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import pi
from pathlib import Path
from statistics import median
from time import monotonic
import fcntl
import os
import subprocess
import sys

from experiments.flexible_execution.adapters.native_room import NativeRoomBackend
from experiments.flexible_execution.public_visual import open_controller,_house
from experiments.task_attack.runtime import append_json
from research.flexed_v8.history import digest,stats
from research.flexed_v8.referee import read,lines,where
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_online import RUNTIME,BASE

# Two exposed rooms and both orders. Retain all measurements, including
# any timing drift after rendering the same view. Use the same sensor
# and segmentation flag as the real matched blocks. No score is computed.
def design():
    return [{"house":h,"path":[x*d for x in (0,1,-1,1,-1,1,0,-1,0,1)]}
        for h,d in ((56,1),(29,-1),(29,1),(56,-1))]

def registration():
    runtime=read(RUNTIME)["runtime"]
    return dict(kind="physical clock calibration only",design=design(),sends=0,
        sources={str(p):digest(p) for p in [Path(__file__),RUNTIME,
            Path("experiments/flexible_execution/adapters/native_room.py"),
            Path("experiments/flexible_execution/public_visual.py")]},
        worlds={str(h):_house(Path(runtime["archive"]),h)[1] for h in (29,56)})

def worker(root,reg,i):
    spec=reg["design"][i]
    if read(root/str(i)/"begin.json")["parent"]!=os.environ.get("FLEXED_CALIBRATION_PARENT"):
        raise ValueError("No reserved local calibration")
    runtime=read(RUNTIME)["runtime"]
    world,sig=_house(Path(runtime["archive"]),spec["house"])
    if sig!=reg["worlds"][str(spec["house"])]:
        raise ValueError("World changed")
    instance=None
    folder=root/str(i)
    try:
        instance=open_controller(world,Path(runtime["build_dir"]),"opengl",os.environ["DISPLAY"],segmentation=True)
        backend=NativeRoomBackend(instance)
        backend.execution_deadline_monotonic=monotonic()+180.
        origin=backend.anchor
        seen=set()
        for k,d in enumerate(spec["path"]):
            previous=where(backend.snapshot(),origin)
            start=monotonic()
            ok=False
            try:
                if k:
                    backend.move({**origin["position"],"yaw":origin["yaw"]+d*pi/2})
                arrived=monotonic()
                meta,_=backend.observe()
                end=monotonic()
                view=where(meta,origin)
                if view!={0:"正面",1:"左侧",-1:"右侧"}[d] or meta["ros_stamp"]<arrived:
                    raise RuntimeError("Missing post-turn frame")
                sig=sha256(meta["data"]).hexdigest()
                (folder/("frame_%02d.jpg"%k)).write_bytes(meta["data"])
                append_json(folder/"action.jsonl",dict(ix=k,before=previous,view=view,visited=view in seen,
                    motion=arrived-start if k else 0.,capture=end-arrived,stamp=meta["ros_stamp"],
                    start=start,end=end,arrival=arrived,sha256=sig,ok=True))
                seen.add(view)
                ok=True
            finally:
                if not ok:
                    append_json(folder/"action.jsonl",dict(ix=k,ok=False,start=start,end=monotonic()))
        write(folder/"done.json",dict(sends=0,complete=True,actions=len(spec["path"])))
    finally:
        if instance is not None:
            instance.stop()

def summarize(root,reg):
    visit=defaultdict(list)
    state={}
    for i,spec in enumerate(reg["design"]):
        f=root/str(i)
        events=lines(f/"action.jsonl")
        if not read(f/"done.json")["complete"] or len(events)!=len(spec["path"]):
            raise ValueError("Incomplete timing arm")
        key=events[0]["sha256"]
        for j,row in enumerate(events):
            if (row["ix"]!=j or not row["ok"] or digest(f/("frame_%02d.jpg"%j))!=row["sha256"]
                    or not row["start"]<=row["arrival"]<=row["stamp"]<=row["end"]):
                raise ValueError("Timing or sensor binding changed")
            if not j:
                continue
            leg=row["before"]+row["view"]
            visit["repeat" if row["visited"] else "new"].append(row["motion"])
            local=state.setdefault(key,{"new":{},"repeat":{},"arms":[]})
            if i not in local["arms"]:
                local["arms"].append(i)
            local["repeat" if row["visited"] else "new"].setdefault(leg,[]).append(row["motion"])
    return dict(states=state,measurements={k:stats(v) for k,v in visit.items()},
                sends=0,registration=digest(root/"registration.json"))

def run(root):
    from scripts.continuing_room_study import worker_command
    reg=registration()
    root.mkdir(exist_ok=False,parents=True)
    write(root/"registration.json",reg)
    with (BASE/"service.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i,spec in enumerate(reg["design"]):
            f=root/str(i)
            f.mkdir()
            parent=str(os.getpid())
            write(f/"begin.json",dict(parent=parent))
            runtime=read(RUNTIME)["runtime"]
            cmd,env=worker_command(runtime,{"id":"cost"},"clock",True,root)
            env["FLEXED_CALIBRATION_PARENT"]=parent
            cmd=cmd[:cmd.index(sys.executable)+1]+["-m","scripts.flexed_v8_returns",str(root),"--worker",str(i)]
            with (f/"worker.log").open("x") as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=250,check=True)
            print("camera timing",i,"done",flush=True)
        data=summarize(root,reg)
        write(root/"summary.json",data)
        print(data["measurements"])

if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--worker",type=int)
    a=parser.parse_args()
    if a.worker is None:
        run(a.root)
    else:
        reg=read(a.root/"registration.json")
        if reg!=registration():
            raise ValueError("Calibration lock changed")
        worker(a.root,reg,a.worker)
