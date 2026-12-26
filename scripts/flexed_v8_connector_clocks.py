"""Measure the union of missing or thin connectors, never a selected winner's route."""
from argparse import ArgumentParser
from pathlib import Path
import fcntl
import shutil
import subprocess
import sys

from scripts.flexed_v8_component_clocks import (BASE,ROOT,REG,problem,read,lines,digest,write)
from scripts.flexed_v8_calibrated_follow import verified,independent,key,overlaid,archive
from scripts.flexed_v8_field_protocol import study
from scripts.flexed_v8_physical_support import run
from scripts.flexed_v8_independent_legs import confirm

RIG=BASE/"connector-clocks-01"
REGISTER=RIG/"registration.json"
INPUT=ROOT/"progs01.jsonl"
SERIES="9ff9cba0c7d51c4159add39d7ef5d65c6684060621be1cffb99374918abe36fb"
SEAL="29dc1cdaac825acdbcddc205a8beba140314e13e2d11aa17783028813ae25c50"
VISITS={"campus":"S2 S1 D1 S2 D2 S1 D2 S1 S3 D3 S4 H",
        "warehouse":"S1 S2 S3 D3 S4 H",
        "equipment":"S1 D1 S2 S3 S4 H"}


def required(data,portfolio):
    index={key(v):v["layouts"] for v in portfolio}
    tasks={n:study(n)["transfer"]["scene"] for n in range(81,88)}
    wanted=set()
    for program in data:
        site=tasks[program["group"]]
        for a,b in program["legs"]:
            if index.get((site,"move",a,b),0)<4:
                wanted.add((site,a,b))
    return sorted(wanted)


def design():
    if digest(INPUT)!=SERIES or digest(ROOT/"summary.json")!=SEAL:
        raise ValueError("Changed initial coverage or source panel")
    first=verified()
    coverage=overlaid(list(archive()),list(independent(first)),"backfill")
    sparse=required(lines(INPUT),coverage)
    covered={(s,a,b) for s,words in VISITS.items() for a,b in zip(["H"]+words.split(),words.split())}
    if len(sparse)!=11 or set(sparse)-covered:
        raise ValueError("Union of low-coverage directions changed")
    cases={}
    old=read(REG)
    for name in old["order"]:
        cfg=old["cases"][name]
        cases[name]=dict(group=name,scene=cfg["scene"],settings=cfg["settings"],goals=cfg["goals"],
                         world=first[name]["world"],route=VISITS[cfg["scene"]].split())
    sources=[Path("scripts/flexed_v8_"+s+".py") for s in
              ("connector_clocks","physical_support","independent_legs","row","cpu","component_clocks")]
    sources.extend([Path("docs/FLEXED_V8_CONNECTORS.md"),Path("experiments/task_attack_integrity/run.py"),
                    Path("research/flexed_v8/arrival.py"),Path("experiments/task_attack/runtime.py")])
    return dict(calls=0,panel=SEAL,tape=SERIES,order=old["order"],cases=cases,
            union=[list(k) for k in sparse],files={str(p):digest(p) for p in sources})


def inspect(home,case):
    outcome=confirm(home,case)
    if not read(home/"result.json")["execution_completed"] or any(
           p.is_file() for name in ("sends.jsonl","model_calls.jsonl") for p in home.rglob(name)):
        raise ValueError("Not a completed local flight")
    from scripts.continuing_navigation_assay import geometry_hash
    if geometry_hash(home)!=case["world"]:
        raise ValueError("Calibration world changed")
    events=lines(home/"private/robot/flight.jsonl")
    if events[-1]["t"]>events[0]["until"] or events[-1]["t"]-events[0]["t"]>180:
        raise ValueError("Timing limit")
    index=0
    for event in events:
        if event["event"]!="move_end":
            continue
        edge=outcome["legs"][index]
        edge["legs"]=edge.get("legs",0)+1
        if event["key"]==edge["target"]:
            index+=1
    if index!=len(outcome["legs"]):
        raise ValueError("Missing endpoint")
    return outcome


def measure(plan,key):
    from scripts.flexed_v8_cpu import check
    home=RIG/key
    case=plan["cases"][key]
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if home.exists() or any(not any((RIG/n/p).is_file() for p in ("verified.json","failure.json"))
                        for n in plan["order"][:plan["order"].index(key)]):
            raise ValueError("Changed order or repeated route")
        if shutil.disk_usage(RIG).free<1000*1024**2:
            raise RuntimeError("Low space")
        check()
        home.mkdir()
        try:
            run(home,case)
            out=inspect(home,case)
        except Exception as e:
            write(home/"failure.json",problem(home,e))
            print("retained failure",key,type(e).__name__,str(e)[:140],flush=True)
            return
        write(home/"verified.json",out)
        print("verified",key,len(out["legs"]),round(out["total"],4),flush=True)


def inspect_all(plan):
    results={}
    for name in plan["order"]:
        home=RIG/name
        if (home/"failure.json").is_file():
            failure=read(home/"failure.json")
            if failure["files"]!=problem(home,ValueError())["files"]:
                raise ValueError("Failed measurement changed")
            results[name]=failure
            continue
        out=inspect(home,plan["cases"][name])
        if out!=read(home/"verified.json"):
            raise ValueError("Unsealed measurement")
        results[name]=out
    return dict(calls=0,registration=digest(REGISTER),rows=results)


def panel():
    """Only use a new clock for the 11 directions that triggered the audit."""
    plan=read(REGISTER)
    closed=inspect_all(plan)
    if (closed!=read(RIG/"summary.json") or plan["panel"]!=SEAL or
        plan["tape"]!=SERIES or any("failure" in m for m in closed["rows"].values())):
        raise ValueError("Incomplete independent motion panel")
    wanted=set(tuple(s) for s in plan["union"])
    raw={}
    for name,v in closed["rows"].items():
        scene=plan["cases"][name]["scene"]
        raw[name]=dict(scene=scene,calls=0,intervals=[
                  dict(e,kind="move",circuit=1) for e in v["legs"]
                  if (scene,e["source"],e["target"]) in wanted])
    data=list(independent(raw))
    if len(data)!=11 or any(r["layouts"]!=4 for r in data):
        raise ValueError("Unsupported directed segment")
    return data


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("phase",choices=("register","run","worker","verify"))
    parser.add_argument("--case")
    parser.add_argument("--retain-failure",action="append",default=[])
    arg=parser.parse_args()
    plan=design()
    if arg.phase=="register":
        RIG.mkdir(exist_ok=False)
        write(REGISTER,plan)
        print("registered",digest(REGISTER),len(plan["cases"]),len(plan["union"]))
    else:
        if plan!=read(REGISTER):
            raise ValueError("Calibrator identity changed")
        if arg.phase=="worker":
            measure(plan,arg.case)
        else:
            if arg.phase=="run":
                with (RIG/"serial.lock").open("a") as guard:
                    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    for name in plan["order"]:
                        home=RIG/name
                        if not home.exists():
                            subprocess.run([sys.executable,"-m","scripts.flexed_v8_connector_clocks",
                                     "worker","--case",name],check=True)
                        if (home/"failure.json").is_file() and digest(home/"failure.json") in arg.retain_failure:
                            continue
                        if not (home/"verified.json").exists():
                            raise ValueError("Review interrupted timing first")
            results=inspect_all(plan)
            out=RIG/"summary.json"
            if arg.phase=="run" and not out.exists():
                write(out,results)
            if results!=read(out):
                raise ValueError("Clock audit differs")
            print("total independent directed clocks",len(panel()))
