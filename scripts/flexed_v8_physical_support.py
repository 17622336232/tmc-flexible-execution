"""Independent movement measurements for missing counterfactual legs only.

Same CPU flight interface and pre-registered layout. A calibration route
contains only the original survey and stops *already* authorized by real
receipts from that survey. No decision, camera question, report, evaluator
value or live robot. The original flights and their scores remain sealed.
"""
from argparse import ArgumentParser
from csv import DictReader
import fcntl
from pathlib import Path
from random import Random
from time import monotonic

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_protocol import BASE,trial,controls,TRANSFER_GROUPS,RELEASE_GROUPS
from scripts.flexed_v8_same_material import verified_run
from scripts.flexed_v8_released_evidence import entries

ROOT=BASE/"material-independent-motion-01"
TRACES=Path("docs/FLEXED_V8_HISTORY_TRANSFER.csv")
STARTS=("S1","S2","S3","S4")


def requested():
    """Cover every changed history control that needs a competitor's time,
    plus the unobserved incumbent on an actual released reorder."""
    wanted={}
    with TRACES.open(newline="") as src:
        for v in DictReader(src):
            if (v["source"]!="all" or v["bank"]!="wider" or not v["used_other"] or
                    not float(v["difference"])):
                continue
            edge,=v["used_other"].split()
            start,end=edge.split("=")[0].split("-")
            if start!=STARTS[-1]:
                raise ValueError("Not a survey-tail change")
            wanted[int(v["group"])]=("history",end)
    for n in RELEASE_GROUPS+TRANSFER_GROUPS:
        if list(entries(n)):
            if n in wanted:
                raise ValueError("Overlapping controls need a new registration")
            wanted[n]=("order",None)
    return wanted


def release(events):
    """No ordering is inferred before the real all-survey receipt."""
    seen=set()
    for e in events:
        if e["event"]!="receipt":
            continue
        if e.get("violations") or e.get("conflict"):
            raise ValueError("Conflicted source")
        seen.update(e["accepted"])
        if set(STARTS)<=seen:
            pending=tuple(e["remaining"])
            if (seen!=set(STARTS) or len(set(pending))!=len(pending)
                    or any(k not in {"D"+s[1:] for s in STARTS} for k in pending)):
                raise ValueError("Unexpected release")
            return pending
    raise ValueError("No complete survey")


def design():
    cases={}
    for n,(why,target) in sorted(requested().items()):
        cfg=trial(n)
        src,calls=verified_run(cfg,"flexed")
        if tuple(q["view"] for job in calls[1:5] for q in job["input"]["question_photos"])!=STARTS:
            raise ValueError("Incompatible survey")
        events=lines(src/"scheduler.jsonl")
        pending=release(events)
        if why=="history":
            if len(pending)>1 or (pending+("H",))[0]!=target:
                raise ValueError("New motion outside released work")
        else:
            entry=next(r for r in events if r.get("stage")=="released-order")
            if (not controls(cfg)["inspection"].collective or entry["selected"]!="reorder"
                    or set(entry["before"])!=set(pending)):
                raise ValueError("Not a released incumbent")
            pending=tuple(entry["before"])
        path=BASE/cfg["id"]/"registration.json"
        stamp=read(path)
        cases[str(n)]=dict(group=n,kind=why,route=list(STARTS+pending+("H",)),settings=stamp["settings"],
                           goals=stamp["goals"],world=stamp["world"],source=digest(path),
                           verified=digest(path.parent/"flexed/digests.json"))
    order=sorted(cases)
    Random(610914).shuffle(order)
    deps=[Path(__file__),TRACES,Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_cpu.py"),
          Path("research/flexed_v8/arrival.py"),Path("research/flexible_scheduling/observed_return.py"),
          Path("experiments/task_attack_integrity/run.py"),Path("scripts/flexed_v8_released_evidence.py")]
    return dict(cases=cases,order=order,files={str(p):digest(p) for p in deps},calls=0,
                purpose="Motion clocks only. No images, no new releases, no delivery scores.")


def run(folder,case):
    from experiments.task_attack_integrity.run import main as simulate
    from scripts.flexed_v8_cpu import command
    from scripts.flexed_v8_row import Flight
    from scripts.continuing_navigation_assay import geometry_hash
    def motion(backend,unused,robot,emit,timeout):
        started=monotonic()
        signal=dict(calls=0,ok=False,group=case["group"],route=case["route"])
        try:
            # Simulation integrity, never supplied as a control input.
            if geometry_hash(folder)!=case["world"]:
                raise ValueError("Different registered layout")
            flight=Flight(backend,robot,4,started+timeout,poses=case["goals"])
            for k in case["route"]:
                flight.move(k)
            signal.update(ok=flight.active=="H" and not flight.blocked,motion=flight.motion)
        except Exception as exc:
            signal.update(error=type(exc).__name__,why=str(exc)[:180])
        write(folder/"movement.json",signal)
        return (dict(outcome="incomplete",records=[],summary="Motion timers only."),
                dict(calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-started))
    simulate(command(folder,case["settings"],180),agent_runner=motion,
             archive_external_rgb=False,clean_robot_effort="camera-only")

def extract(raw,route):
    edges=[]
    prev="H"
    t=0.
    start=None
    used=0.
    for e in raw:
        if e["t"]<t or e["event"] in {"move_failure","camera_start","camera_end"}:
            raise ValueError("Invalid movement trace")
        t=e["t"]
        if e["event"]=="move_start":
            if start is not None:
                raise ValueError("Parallel use of the same body")
            start=e
        elif e["event"]=="move_end":
            if not start or start["key"]!=e["key"] or t<=start["t"]:
                raise ValueError("Unmatched movement")
            used+=t-start["t"]
            start=None
            k=e["key"]
            if k.startswith(("via-","home-leg-")):
                continue
            edges.append(dict(source=prev,target=k,seconds=used))
            prev=k
            used=0.
    if start or used or prev!="H" or [v["target"] for v in edges]!=list(route):
        raise ValueError("Unverified movement sequence")
    return edges


def verify(folder,case):
    from research.flexed_v8.mobile_referee import close
    receipt=folder/"movement.json"
    raw=folder/"private/robot/flight.jsonl"
    evidence=read(receipt)
    if (not evidence["ok"] or evidence["calls"] or evidence["route"]!=case["route"] or
            evidence["group"]!=case["group"] or not 0<evidence["motion"]<=180 or
            any((raw.parent/k).exists() for k in ("sends.jsonl","model_calls.jsonl"))):
        raise ValueError("Motion measurement incomplete")
    log=lines(raw)
    if (log[0]["event"]!="start" or
            any(log[0]["goals"][k]!=p for k,p in case["goals"].items())):
        raise ValueError("Changed public station")
    ends=[x for x in log if x["event"]=="move_end"]
    if not ends or not close(ends[-1]["actual"],log[0]["goals"]["H"]):
        raise ValueError("Unverified return")
    edges=extract(log,case["route"])
    total=sum(v["seconds"] for v in edges)
    if not 0<=evidence["motion"]-total<.5:
        raise ValueError("Unreconciled motion clock")
    return dict(edges=edges,total=total,source=digest(receipt),log=digest(raw),calls=0)


def main():
    p=ArgumentParser()
    p.add_argument("phase",choices=("register","run","verify"))
    opt=p.parse_args()
    plan=design()
    record=ROOT/"registration.json"
    if opt.phase=="register":
        ROOT.mkdir(exist_ok=False)
        write(record,plan)
        print(digest(record),[(k,plan["cases"][k]["route"]) for k in plan["order"]])
        return
    if read(record)!=plan:
        raise ValueError("Changed motion registration")
    if opt.phase=="run":
        from scripts.flexed_v8_cpu import check
        check()
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output={}
        for name in plan["order"]:
            folder=ROOT/name
            case=plan["cases"][name]
            raw=folder/"verified.json"
            failure=folder/"failure.json"
            if not folder.exists():
                if opt.phase!="run":
                    raise ValueError("Not attempted")
                print("measure",name,case["route"],flush=True)
                try:
                    run(folder,case)
                except Exception as exc:
                    folder.mkdir(exist_ok=True)
                    write(failure,dict(failure=type(exc).__name__,reason=str(exc)[:180]))
            if failure.exists():
                output[name]=read(failure)
                print(name,"retained",output[name]["failure"],flush=True)
                continue
            try:
                m=verify(folder,case)
            except Exception as exc:
                if raw.exists() or opt.phase!="run":
                    raise
                output[name]=dict(failure=type(exc).__name__,reason=str(exc)[:180])
                write(failure,output[name])
                print(name,"incomplete",type(exc).__name__,flush=True)
                continue
            if not raw.exists() and opt.phase=="run":
                write(raw,m)
            if read(raw)!=m:
                raise ValueError("Changed physical measurement")
            output[name]=m
            print(name,[round(v["seconds"],3) for v in m["edges"]],flush=True)
        file=ROOT/"summary.json"
        results=dict(registration=digest(record),rows=output,calls=0)
        if not file.exists() and opt.phase=="run":
            write(file,results)
        if read(file)!=results:
            raise ValueError("Changed summary")


if __name__=="__main__":
    main()
