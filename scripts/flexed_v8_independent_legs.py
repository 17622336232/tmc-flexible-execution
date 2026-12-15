"""Recover missing motion-only controls from a repeated ROS startup failure.

Preserve the original checks, including the signed accounting discrepancy.
An existing physical log can *never* cause a new launch. Movement evidence
uses the same elapsed start/end events as the four online methods. The
internal movement accumulator closes *before* the move_end record, so the
timestamp difference can be negative. Record both and require agreement
within one millisecond plus matching start, end and every measured pose.
No replacement of online arms, model requests, photographs or task scores.
"""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import subprocess
import sys

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_physical_support import BASE,ROOT,design,run,extract

EXTRA=BASE/"material-independent-motion-02"


def initial(key):
    home=ROOT/key
    if (home/"verified.json").is_file():
        return "sealed"
    fail=read(home/"failure.json")
    if (home/"movement.json").is_file():
        if fail.get("reason")=="Unreconciled motion clock":
            return "clock-check"
        return "no-replacement"
    result=read(home/"result.json")
    why=(result.get("error") or {}).get("message")
    if (not result.get("execution_completed") and why==
            "ROS / RGB / LiDAR / external RGB not ready within startup timeout" and
            not any((home/"private/robot"/f).exists() for f in
                    ("flight.jsonl","sends.jsonl","model_calls.jsonl"))):
        return "unstarted"
    return "no-replacement"


def confirm(folder,case):
    from research.flexed_v8.mobile_referee import close
    acc=folder/"movement.json"
    ledger=folder/"private/robot/flight.jsonl"
    trace=lines(ledger)
    m=read(acc)
    if (m["group"]!=case["group"] or not m["ok"] or m["calls"] or m["route"]!=case["route"]
            or any((ledger.parent/k).exists() for k in ("sends.jsonl","model_calls.jsonl"))
            or trace[0]["event"]!="start" or not 0<m["motion"]<=180
            or any(trace[0]["goals"][k]!=p for k,p in case["goals"].items())):
        raise ValueError("Flight or independent clock missing")
    goals=trace[0]["goals"]
    moves=[v for v in trace if v["event"]=="move_start"]
    arrival=[v for v in trace if v["event"]=="move_end"]
    if len(moves)!=len(arrival) or not moves or not close(arrival[-1]["actual"],goals["H"]):
        raise ValueError("Unpaired physical steps or failed return")
    for a,b in zip(moves,arrival):
        if (not close(b["actual"],a["goal"]) or a["key"]!=b["key"] or
                a["key"] in goals and not close(a["goal"],goals[a["key"]])):
            raise ValueError("Visit not independently verified")
    legs=extract(trace,case["route"])
    duration=sum(v["seconds"] for v in legs)
    gap=m["motion"]-duration
    if abs(gap)>.001:
        raise ValueError("Movement intervals do not reconcile")
    return dict(group=case["group"],calls=0,legs=legs,total=duration,gap=gap,
                log=digest(ledger),movement=digest(acc))


def manifest():
    previous=read(ROOT/"summary.json")
    plan=read(ROOT/"registration.json")
    if (previous["registration"]!=digest(ROOT/"registration.json") or plan!=design()
            or previous["calls"] or sorted(previous["rows"])!=sorted(plan["order"])):
        raise ValueError("Incomplete measurement bank")
    for k,v in previous["rows"].items():
        if v!=read(ROOT/k/("failure.json" if "failure" in v else "verified.json")):
            raise ValueError("Registration mismatch")
    return dict(initial=previous["registration"],prior=digest(ROOT/"summary.json"),
                source=digest(Path(__file__)),why={k:initial(k) for k in plan["order"]},
                order=plan["order"],calls=0)

def measurements():
    registration=EXTRA/"registration.json"
    plan=manifest()
    data=read(EXTRA/"summary.json")
    if (read(registration)!=plan or data["registration"]!=digest(registration)
            or plan["order"]!=list(data["rows"]) or data["calls"]):
        raise ValueError("Disputed independent timer")
    cases=read(ROOT/"registration.json")["cases"]
    for k,v in data["rows"].items():
        if v.get("failure"):
            continue
        folder=(EXTRA if plan["why"][k]=="unstarted" else ROOT)/k
        if v!=confirm(folder,cases[k]):
            raise ValueError("Changed independent movement result")
        yield int(k),v


def main():
    parser=ArgumentParser()
    parser.add_argument("phase",choices=("register","check","measure","worker","verify"))
    parser.add_argument("--case",default="")
    args=parser.parse_args()
    if args.phase=="verify":
        print([(n,round(v["total"],4)) for n,v in measurements()])
        return
    plan=manifest()
    cases=read(ROOT/"registration.json")["cases"]
    record=EXTRA/"registration.json"
    if args.phase=="register":
        EXTRA.mkdir(exist_ok=False)
        write(record,plan)
        print(digest(record),plan["why"])
        return
    if read(record)!=plan:
        raise ValueError("Changed timer design")
    if args.phase=="worker":
        from scripts.flexed_v8_cpu import check
        k=args.case
        if plan["why"].get(k)!="unstarted" or (EXTRA/k).exists() or initial(k)!="unstarted":
            raise ValueError("No duplicate measurement")
        check()
        run(EXTRA/k,cases[k])
        return
    if args.phase=="check":
        print(plan["why"])
        return
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out={}
        for k in plan["order"]:
            start=plan["why"][k]=="unstarted"
            folder=(EXTRA if start else ROOT)/k
            if start and not folder.exists():
                print("first motion",k,flush=True)
                subprocess.run([sys.executable,"-u","-m","scripts.flexed_v8_independent_legs",
                                "worker","--case",k],check=True)
            try:
                if plan["why"][k]=="no-replacement":
                    raise ValueError("Retained measurement failure")
                result=confirm(folder,cases[k])
                print(k,round(result["gap"]*1000,4),"ms",round(result["total"],4),"s",flush=True)
            except Exception as exc:
                result=dict(failure=type(exc).__name__,reason=str(exc)[:140])
                print(k,"retained",result["failure"],flush=True)
            out[k]=result
        write(EXTRA/"summary.json",dict(rows=out,registration=digest(record),calls=0))


if __name__=="__main__":
    main()
