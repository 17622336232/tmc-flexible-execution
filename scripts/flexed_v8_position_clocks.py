"""Simulated local motion only. Keep all attempts and verify direct reachability."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import fcntl
import os
import subprocess
import sys

from scripts import flexed_v8_window_clocks as rig

HOME=rig.BASE/"position-clocks-01"
LOCK="29dc3f76a80b710cedff9e6d0701f8ddd996cbedb2d2e078d564597ee506ef97"
REG=HOME/"registration.json"


def register():
    policy=Path("docs/FLEXED_V8_POSITION_CLOCKS.md")
    cfg=rig.read(rig.REGISTRATION)
    if rig.digest(policy)!=LOCK or any(rig.digest(Path(k))!=v for k,v in cfg["files"].items()):
        raise ValueError("Check calibration versions")
    names=[]
    cases={}
    for part in ("near","other"):
        for n in cfg["order"]:
            k=n+"-"+part
            data=cfg["cases"][n]
            route="S3 H" if part=="near" else ("S2 D4 S2 S4 S2 H" if data["scene"]=="campus"
                            else "S2 D4 S2 D3 S3 D4 S3 D1 S4 S2 S4 S2 H")
            cases[k]=dict(data,route=("S1 S2 S3 S4 "+route).split(),group=k,source=n)
            names.append(k)
    return dict(calls=0,previous=rig.digest(rig.REGISTRATION),files=dict(cfg["files"],
                **{str(p):rig.digest(p) for p in (policy,Path("scripts/flexed_v8_position_clocks.py"))}),
                order=names,cases=cases)


def admit(home,config):
    from scripts.flexed_v8_row import Flight
    normal=Flight.move
    def observed(flight,site,**kw):
        result=normal(flight,site,**kw)
        if site=="S4" and not (home/"admission.json").exists():
            if set(flight.visited)!={"S1","S2","S3","S4"}:
                raise ValueError("No verified row for the map check")
            notes={}
            for k in ("S1","S2","S3"):
                begin=monotonic()
                try:
                    flight.platform.check_goal(flight.goals[k])
                    notes[k]=dict(open=True)
                except ValueError as e:
                    notes[k]=dict(open=False,code=getattr(e,"code",None),
                                   reason=(getattr(e,"evidence",None) or {}).get("map_query_reason"))
                notes[k]["seconds"]=monotonic()-begin
            rig.write(home/"admission.json",notes)
        return result
    with patch.object(Flight,"move",observed):
        rig.run(home,config)


def audit(home,case):
    entry=rig.inspect(home,case)
    menu=rig.read(home/"admission.json")
    if set(menu)!={"S1","S2","S3"} or any(type(v["open"])!=bool or not 0<=v["seconds"]<1.
                                                for v in menu.values()):
        raise ValueError("Missing map status")
    return dict(entry,admission=menu,scene=case["scene"],source=case["source"])


def worker(cfg,n):
    from scripts.flexed_v8_cpu import check
    if (os.getenv("ROS_MASTER_URI")!="http://127.0.0.1:11962" or
            os.getenv("GAZEBO_MASTER_URI")!="http://127.0.0.1:11963"):
        raise ValueError("Use isolated local simulation ports")
    check()
    if n not in cfg["order"]:
        raise ValueError("Outside registered routes")
    home=HOME/n
    with (rig.BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if rig.shutil.disk_usage(HOME).free<1024**3:
            raise RuntimeError("Insufficient local archive space")
        home.mkdir(exist_ok=False)
        try:
            admit(home,cfg["cases"][n])
            entry=audit(home,cfg["cases"][n])
        except Exception as e:
            rig.write(home/"failure.json",rig.problem(home,e))
            print("Retained",n,type(e).__name__,str(e)[:150],flush=True)
            return
        rig.write(home/"verified.json",entry)
        print("Verified",n,round(entry["total"],3),[k for k,v in entry["admission"].items() if v["open"]],flush=True)


def collect(cfg,run):
    records={}
    with (HOME/"serial.lock").open("a") as series:
        fcntl.flock(series,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for n in cfg["order"]:
            home=HOME/n
            if run and not home.exists():
                subprocess.run([sys.executable,"-m","scripts.flexed_v8_position_clocks","worker","--case",n],check=True)
            if (home/"failure.json").exists():
                failure=rig.read(home/"failure.json")
                if failure["files"]!=rig.problem(home,ValueError())["files"]:
                    raise ValueError("Failure archive changed")
                records[n]=failure
                if run and not (home/"movement.json").exists():
                    raise RuntimeError("Inspect startup error before moving on")
            else:
                actual=audit(home,cfg["cases"][n])
                if rig.read(home/"verified.json")!=actual:
                    raise ValueError("Changed calibration record")
                records[n]=actual
    summary=dict(calls=0,registration=rig.digest(REG),rows=records)
    p=HOME/"summary.json"
    if run and not p.exists():
        rig.write(p,summary)
    if p.exists() and rig.read(p)!=summary:
        raise ValueError("Incorrect summary")
    return summary


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("action",choices=("register","run","worker","verify"))
    a.add_argument("--case")
    args=a.parse_args()
    cfg=register()
    if args.action=="register":
        HOME.mkdir(exist_ok=False,parents=True)
        rig.write(REG,cfg)
        print(rig.digest(REG),len(cfg["order"]))
    elif rig.read(REG)!=cfg:
        raise ValueError("Registration changed")
    elif args.action=="worker":
        worker(cfg,args.case)
    else:
        print("Records",len(collect(cfg,args.action=="run")["rows"]))
