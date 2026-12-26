"""CPU simulation only. No model or vehicle. Disjoint calibration scenes.

Acquire motion and camera clocks for all directed detail edges without
conditioning a path on a simulated outcome. No scene content is examined.
"""
from argparse import ArgumentParser
from collections import Counter
import fcntl
from itertools import permutations
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

from research.flexed_v8.history import digest
from research.flexed_v8.inspection import stations
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_body_history import events,BodyClock,BASE

ROOT=BASE/"component-clocks-01"
REG=ROOT/"registration.json"
FAMILIES=(("equipment","cracks"),("campus","fire_and_access"),("warehouse","shortage"))
SITES=tuple("S%d"%i for i in range(1,5))
DEP=("scripts/flexed_v8_row.py","scripts/flexed_v8_cpu.py","scripts/flexed_v8_body_history.py",
     "research/flexed_v8/arrival.py","research/flexed_v8/motion_feedback.py",
     "research/flexible_scheduling/observed_return.py","experiments/task_attack_integrity/run.py",
     "experiments/task_attack/runtime.py","docs/FLEXED_V8_COMPONENT_CLOCKS.md")


def routes(index):
    result=[]
    for j in range(4):
        close=tuple("D%d"%(1+(index+j+d)%4) for d in (0,1,-1,2))
        result.append(list(SITES+close+("H",)))
    pairs=[(a,b) for trip in result for a,b in zip(trip[4:7],trip[5:8])]
    if sorted(pairs)!=sorted(permutations(("D1","D2","D3","D4"),2)):
        raise ValueError("Incomplete route balance")
    return result


def design():
    cases={}
    for j in range(4):
        for scene,family in FAMILIES:
            serial=len(cases)+1
            name="%02d-%s"%(serial,scene)
            cfg=dict(family=family,source_profile="independent",equipment_count=4,seed=983440+serial)
            cases[name]=dict(settings=cfg,goals=stations(scene,4),scene=scene,routes=routes(j))
    return dict(calls=0,seconds=360,motion=240,order=list(cases),cases=cases,code=digest(Path(__file__)),
                files={k:digest(Path(k)) for k in DEP})


def run(home,case):
    from scripts.flexed_v8_cpu import command,check
    from scripts.flexed_v8_row import Flight
    from research.flexible_scheduling.observed_return import ObservedTrail
    from experiments.task_attack_integrity.run import main as simulate
    from scripts.continuing_navigation_assay import geometry_hash
    check()
    def movement(backend,unused,robot,emit,timeout):
        start=monotonic()
        signal=dict(calls=0,ok=False,world=geometry_hash(home),routes=case["routes"])
        try:
            flight=Flight(backend,robot,4,start+timeout,poses=case["goals"])
            for i,route in enumerate(case["routes"]):
                if flight.active!="H" or flight.blocked:
                    raise ValueError("Unverified departure")
                flight.visited.clear()
                flight.trail=ObservedTrail(flight.start)
                flight.event("circuit",number=i+1)
                flight.photograph()
                for k in route:
                    flight.move(k)
                    if flight.motion>240:
                        raise TimeoutError("Motion budget")
                    if k!="H":
                        flight.photograph()
                print(home.name,"circuit",i+1,"motion",round(flight.motion,3),flush=True)
            signal.update(ok=flight.active=="H" and not flight.blocked,motion=flight.motion)
        except Exception as exc:
            signal.update(error=type(exc).__name__,why=str(exc)[:180])
        write(home/"movement.json",signal)
        return (dict(outcome="incomplete",records=[],summary="Independent hardware timing in CPU simulation."),
                dict(calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-start))
    simulate(command(home,case["settings"],360),agent_runner=movement,
             archive_external_rgb=False,clean_robot_effort="camera-only")


def verify(home,case):
    from research.flexed_v8.mobile_referee import close
    from scripts.continuing_navigation_assay import geometry_hash
    m=read(home/"movement.json")
    robot=home/"private/robot"
    path=robot/"flight.jsonl"
    if (not m["ok"] or m["calls"] or m["routes"]!=case["routes"] or not 0<m["motion"]<=240
            or m["world"]!=geometry_hash(home) or not read(home/"result.json")["execution_completed"]
            or any(p.is_file() for suffix in ("sends.jsonl","model_calls.jsonl") for p in home.rglob(suffix))):
        raise ValueError("Incomplete or invalid simulation")
    log=lines(path)
    start=log[0]
    if (start["event"]!="start" or any(start["goals"][k]!=v for k,v in case["goals"].items())
            or log[-1]["t"]>start["until"] or log[-1]["t"]-start["t"]>360
            or any(a["t"]>b["t"] for a,b in zip(log,log[1:]))):
        raise ValueError("Invalid timing domain")
    current=None
    pictures=set()
    for step in log:
        if step["event"]=="move_start":
            current=step
        elif step["event"]=="move_end":
            k=step["key"]
            if (not current or current["key"]!=k or not close(step["actual"],current["goal"])
                    or k in start["goals"] and not close(current["goal"],start["goals"][k])):
                raise ValueError("Unverified destination")
            current=None
        elif step["event"]=="camera_end":
            photo=step["name"]
            meta=read(robot/(photo+".json"))
            if (photo in pictures or meta["epoch"]!=start["epoch"] or meta["key"]!=step["key"]
                    or step["sha256"]!=meta["sha256"] or meta["image_id"]!=photo
                    or not meta["after"]<meta["ros_stamp"] or not meta["camera_begin"]<=meta["received"]<=step["t"]
                    or not close(meta,start["goals"][step["key"]]) or digest(robot/(photo+".jpg"))!=meta["sha256"]):
                raise ValueError("Unverified exposure")
            pictures.add(photo)
    idx=[i for i,v in enumerate(log) if v["event"]=="circuit"]
    if [log[i]["number"] for i in idx]!=list(range(1,5)) or len(pictures)!=36:
        raise ValueError("Wrong camera or circuit count")
    times=[]
    goals=BodyClock(Path("."),case["scene"]).goals
    for j,(i,k) in enumerate(zip(idx,idx[1:]+[len(log)])):
        series=list(events([start]+log[i:k],goals))
        route=case["routes"][j]
        expected=[("photo","H")]
        for target in route:
            expected.append(("move",target))
            if target!="H":
                expected.append(("photo",target))
        if [(kind,b) for kind,a,b,dt,len_ in series]!=expected:
            raise ValueError("Sequence mismatch")
        times.extend([dict(kind=kind,source=a,target=b,seconds=t,legs=length,circuit=j+1)
                      for kind,a,b,t,length in series])
    gap=m["motion"]-sum(row["seconds"] for row in times if row["kind"]=="move")
    if abs(gap)>.01:
        raise ValueError("Cumulative timer differs")
    return dict(scene=case["scene"],world=m["world"],file=digest(path),signal=digest(home/"movement.json"),
               intervals=times,gap=gap,seconds=log[-1]["t"]-start["t"],calls=0)


def problem(home,exc):
    return dict(failure=type(exc).__name__,reason=str(exc)[:200],files={
                str(p.relative_to(home)):digest(p) for p in sorted(home.rglob("*"))
                if p.is_file() and p.name!="failure.json"})


def load(registered=None,*,partial=False):
    reg=read(REG) if registered is None else registered
    seen=set()
    for name in reg["order"]:
        d=ROOT/name
        if not d.exists() and partial:
            return
        if (d/"failure.json").exists():
            failure=read(d/"failure.json")
            if failure["files"]!=problem(d,ValueError())["files"] or (d/"verified.json").exists():
                raise ValueError("Invalid failure seal")
            yield name,failure
        else:
            payload=read(d/"verified.json")
            if payload!=verify(d,reg["cases"][name]) or payload["world"] in seen:
                raise ValueError("Changed clock or duplicate world")
            seen.add(payload["world"])
            yield name,payload


def main():
    p=ArgumentParser()
    p.add_argument("phase",choices=("register","run","worker","verify"))
    p.add_argument("--case")
    p.add_argument("--retain-failure",action="append",default=[],
                   help="Reviewed digest of a sealed failure. No replacement.")
    opt=p.parse_args()
    reg=design()
    if opt.phase=="register":
        ROOT.mkdir(exist_ok=False)
        write(REG,reg)
        print(digest(REG),len(reg["order"]),"layouts, zero calls")
        return
    if (reg!=read(REG) or opt.phase=="worker" and opt.case not in reg["order"]):
        raise ValueError("Changed manifest")
    if opt.phase=="worker":
        name=opt.case
        home=ROOT/name
        with (BASE/"service.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if home.exists() or any(not ((ROOT/k/"verified.json").exists() or (ROOT/k/"failure.json").exists())
                                     for k in reg["order"][:reg["order"].index(name)]):
                raise ValueError("Changed order or already attempted")
            if shutil.disk_usage(ROOT).free<1000*1024**2:
                raise RuntimeError("Insufficient workspace for timing")
            home.mkdir()
            try:
                run(home,reg["cases"][name])
                measurement=verify(home,reg["cases"][name])
            except Exception as e:
                write(home/"failure.json",problem(home,e))
                print("retained",name,type(e).__name__,str(e)[:180],flush=True)
                return
            write(home/"verified.json",measurement)
            print("verified",name,round(measurement["seconds"],3),flush=True)
        return
    if opt.phase=="run":
        with (ROOT/"serial.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for name in reg["order"]:
                ep=ROOT/name
                if not ep.exists():
                    subprocess.run([sys.executable,"-m","scripts.flexed_v8_component_clocks","worker",
                                    "--case",name],check=True)
                if (ep/"failure.json").exists() and digest(ep/"failure.json") in opt.retain_failure:
                    continue
                if not (ep/"verified.json").exists():
                    raise ValueError("Investigate failed or interrupted calibration before continuing")
    summary=dict(registration=digest(REG),results=dict(load(reg)),calls=0)
    out=ROOT/"summary.json"
    if not out.exists() and opt.phase=="run":
        write(out,summary)
    if read(out)!=summary:
        raise ValueError("Summary mismatch")
    print(Counter(r.get("failure","verified") for r in summary["results"].values()))


if __name__=="__main__":
    main()
