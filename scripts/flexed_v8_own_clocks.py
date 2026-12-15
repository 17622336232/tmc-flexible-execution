"""Re-run the history control without borrowing other arms' motion or shutter times.

Original photos, answers and their visible context stay fixed. Unknown
movements require a separately registered CPU measurement from the same
layout. A different release order is tested with synthetic service only.
Neither path changes any online result.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import clock_data
from scripts.flexed_v8_history_match import EVALUATE,FORECAST,sources,readers
from scripts.flexed_v8_released_evidence import PHASES,ORDERS,prior,roll,entries
from scripts.flexed_v8_same_material import Unsupported,Recording,verified_run,trial,paired_execution


from scripts.flexed_v8_independent_legs import (
    EXTRA,ROOT,manifest,confirm,measurements as original_motions)
from scripts.flexed_v8_physical_support import BASE,run as measure


WAITED=BASE/"material-independent-motion-03"


def ready_design():
    """Only untouched moves that were rejected at the initial map check."""
    approved=dict(original_motions())
    failed=read(EXTRA/"summary.json")
    pending={}
    for k,r in failed["rows"].items():
        if int(k) in approved or not r.get("failure"):
            continue
        prev=EXTRA/k
        rows=lines(prev/"private/robot/flight.jsonl")
        mark=read(prev/"movement.json")
        if (mark["ok"] or mark.get("error")!="VisualGeometryError" or mark["calls"] or
                not rows or rows[0]["event"]!="start" or
                any(v["event"] not in ("start","sample_path") for v in rows)):
            continue
        _,calls=verified_run(trial(int(k)),"flexed")
        record=calls[0]
        time=record["return_monotonic_seconds"]-record["dispatched_monotonic_seconds"]
        if not record.get("output") or not 0<time<=45:
            raise ValueError("Unobserved planning interval")
        pending[k]=dict(start_wait=time,prior=digest(prev/"movement.json"),
                        initial=digest(prev/"private/robot/flight.jsonl"))
    return dict(phase=pending,source=digest(Path(__file__)),calls=0,
                inputs=digest(EXTRA/"summary.json"))


def acquire(action,case=None):
    import sys
    import subprocess
    import fcntl
    from time import sleep
    from unittest.mock import patch
    from scripts.flexed_v8_cpu import check
    from scripts import flexed_v8_row as flight
    plan=ready_design()
    cases=read(ROOT/"registration.json")["cases"]
    reg=WAITED/"registration.json"
    if action=="register":
        WAITED.mkdir(exist_ok=False)
        write(reg,plan)
        print(digest(reg),{k:v["start_wait"] for k,v in plan["phase"].items()})
        return
    if read(reg)!=plan:
        raise ValueError("Changed pre-motion control")
    if action=="worker":
        if case not in plan["phase"] or (WAITED/case).exists():
            raise ValueError("Unregistered or already opened")
        check()
        class WithStartWait(flight.Flight):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw)
                seconds=plan["phase"][case]["start_wait"]
                self.event("stationary-begin",seconds=seconds)
                sleep(seconds)
                self.event("stationary-end")
        with patch.object(flight,"Flight",WithStartWait):
            measure(WAITED/case,cases[case])
        return
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bank={}
        for key in plan["phase"]:
            if not (WAITED/key).exists():
                subprocess.run([sys.executable,"-u","-m","scripts.flexed_v8_own_clocks",
                                "--prepare","worker","--case",key],check=True)
            try:
                bank[key]=confirm(WAITED/key,cases[key])
                print(key,bank[key]["total"],flush=True)
            except Exception as err:
                bank[key]=dict(failure=type(err).__name__,reason=str(err)[:140])
        write(WAITED/"summary.json",dict(rows=bank,registration=digest(reg),calls=0))


def measurements():
    yield from original_motions()
    original=read(ROOT/"registration.json")["cases"]
    data=read(WAITED/"summary.json")
    reg=WAITED/"registration.json"
    plan=ready_design()
    if (plan!=read(reg) or digest(reg)!=data["registration"] or
            data["calls"] or set(plan["phase"])!=set(data["rows"])):
        raise ValueError("Changed stationary control")
    for key,observed in data["rows"].items():
        if observed.get("failure"):
            continue
        actions=lines(WAITED/key/"private/robot/flight.jsonl")
        a,b=actions[1:3]
        if (a["event"]!="stationary-begin" or b["event"]!="stationary-end" or
                b["t"]-a["t"]<plan["phase"][key]["start_wait"]
                or observed!=confirm(WAITED/key,original[key])):
            raise ValueError("Unverified initial wait or movement")
        yield int(key),observed


class Clock:
    def __init__(self,n,extra):
        from scripts.flexed_v8_material_protocol import BASE
        cfg=trial(n)
        origin,_=verified_run(cfg,"flexed")
        body=origin.parent/"flight"
        _,moves,open_action=clock_data(BASE/cfg["id"]/"flexed")
        if open_action:
            raise Unsupported("unclosed-action")
        old=defaultdict(list)
        last="H"
        cursor=0.
        for a,b,kind,site in moves:
            if kind=="move":
                cursor+=b-a
                if site.startswith(("via-","home-leg-")):
                    continue
                old[kind,last,site].append(cursor)
                last=site
                cursor=0.
            elif kind=="photo" and site==last and not cursor:
                old[kind,last,last].append(b-a)
            else:
                raise ValueError("Unbound material clock")
        self.frames={}
        for event in lines(body/"flight.jsonl"):
            if event["event"]=="camera_end":
                photo=body/(event["name"]+".jpg")
                if digest(photo)!=event["sha256"]:
                    raise ValueError("Unverified local image")
                self.frames.setdefault(event["key"],photo)
        self.clocks={k:median(v) for k,v in old.items()}
        self.additional={}
        self.check=[]
        self.add(extra)
        self.missing=None
        self.used=[]

    def add(self,rows):
        """Only changed edges can have new clocks, never a new photo."""
        for v in rows:
            k=("move",v["source"],v["target"])
            if not 0<v["seconds"]<180 or k in self.additional:
                raise ValueError("Invalid added edge")
            if k in self.clocks:
                self.check.append(abs(self.clocks[k]-v["seconds"]))
            else:
                self.additional[k]=v["seconds"]

    def __call__(self,kind,src,dst):
        key=kind,src,dst
        if key in self.clocks:
            return self.clocks[key]
        if key in self.additional:
            self.used.append(src+"-"+dst)
            return self.additional[key]
        self.missing="unobserved-leg" if kind=="move" else "unobserved-shot"
        raise Unsupported(self.missing)


def compare(n,extra,series):
    base=None
    for category,seconds,write_s,name,probe in series:
        timer=None
        try:
            timer=Clock(n,extra)
            value=probe(timer)
            if timer.missing or value["expired"]:
                raise Unsupported(timer.missing or "calculation-limit")
            if base is None and name in ("deployed","unchanged"):
                base=value["elapsed"]
            if base is None:
                raise Unsupported("no-reference")
            result=dict(status="controlled",elapsed=value["elapsed"],extra=round(value["elapsed"]-base,6),
                        wait=value["wait"],motion=value["travel"],calls=value["calls"],local=value["P"],
                        forward=value["G"],used=" ".join(timer.used),
                        checked_edges=len(timer.check),max_drift=round(max(timer.check,default=0.),6))
        except Unsupported as err:
            result=dict(status=timer.missing if timer and timer.missing else str(err),
                        elapsed=None,extra=None,wait=None,motion=None,calls=None,local=None,
                        forward=None,used=None,checked_edges=None,max_drift=None)
        yield dict(group=n,scope=category,sim_service=seconds,sim_write=write_s,bank=name,**result)


def comparisons():
    recovered=dict(measurements())
    tags,data=readers(),read(FORECAST)
    for n in EVALUATE:
        addition=recovered.get(n,{}).get("legs",[])
        cfg=trial(n)
        field,banks=sources(n,tags,data)
        def replay(timer,old):
            h=dict(read(cfg["history"]),two_views=old)
            return paired_execution(n,h,Recording(n,"flexed",timer),"full")
        variants=[("history",None,None,k,lambda t,r=r:replay(t,r)) for k,r,_ in banks[:2]]
        yield from compare(n,addition,variants)
        for bits in entries(n):
            for time,upload in PHASES:
                def experiment(clock,key):
                    return roll(n,bits,prior(n),clock,time,upload,key)
                variants=[("release",time,upload,k,lambda t,k=k:experiment(t,k)) for k in ORDERS]
                yield from compare(n,addition,variants)


def timing(rows,plan):
    for k in plan["order"]:
        n=int(k)
        if n not in rows:
            yield dict(group=n,first=plan["why"][k],status="missing",
                       origin=None,destination=None,duration=None,discrepancy_ms=None)
            continue
        value=rows[n]
        for leg in value["legs"]:
            yield dict(group=n,first=plan["why"][k],status=("after-start-wait" if (WAITED/k).exists() else "observed"),
                       origin=leg["source"],destination=leg["target"],duration=round(leg["seconds"],7),
                       discrepancy_ms=round(1000*value["gap"],6))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("raw",type=Path,nargs="?")
    parser.add_argument("--prepare",choices=("register","run","worker"))
    parser.add_argument("--case")
    parser.add_argument("--table",type=Path)
    parser.add_argument("--timing",type=Path)
    args=parser.parse_args()
    if args.prepare:
        acquire(args.prepare,args.case)
        raise SystemExit
    if not args.raw:
        parser.error("A new local result file is required")
    data=list(comparisons())
    write(args.raw,data)
    if args.table:
        save_table(args.table,data)
    if args.timing:
        save_table(args.timing,list(timing(dict(measurements()),manifest())))
    for r in data:
        if r["extra"]!=0.:
            print(*r.values())
