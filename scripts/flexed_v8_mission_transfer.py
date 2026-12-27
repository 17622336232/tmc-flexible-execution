"""Replay real first-turn programs in the common, offline ROS event model."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8.connection import SimulatedOpening
from research.flexed_v8.development import REMOVAL
from scripts.flexed_v8_mission_protocol import (PLACES,SOURCES,study,registered,admission,positions,
        BASE,HOME,digest,read,ARM)
from scripts.flexed_v8_integrated_trials import (parameters,engine,identity,PHASES,design,CAMPUS,
        FIXTURES,PAPERS,lines)
from scripts import flexed_v8_integrated_trials as original
from scripts.flexed_v8_entry_pace import opening
from scripts.flexed_v8_integrated_report import compare,controls
from scripts.flexed_v8_program_control import entry
from scripts.flexed_v8_context_measure import save

LOCK="238ae8a26da282be89d5cffd7e095e1a66095ed9061cff81ee64e7f2872d0f7a"
TYPES=tuple(REMOVAL)+PAPERS
PROC=None
ASSIGN=dict(zip(SOURCES,PLACES))


def tasks(subset=SOURCES):
    cases=design()
    for k in subset:
        for mask,f,clock in product(sorted(set(cases[k])),FIXTURES if k in CAMPUS else ("",),PHASES):
            for name in TYPES:
                yield k,mask,f,clock,name


@lru_cache(None)
def programs(source):
    """Only the first proposal and observed opening are admitted from the new flight."""
    n=ASSIGN[source]
    word=study(n)
    cfg,menus,_,platform,stops,_=parameters(87)[source]
    if (word["instruction"]!=cfg["instruction"] or word["transfer"]!=cfg["transfer"]
            or word["execution_scope"]!=cfg["execution_scope"]):
        raise ValueError("Unmatched task")
    folder=BASE/word["id"]
    if not all((folder/m/"digests.json").is_file() for m in ARM):
        raise ValueError("No open or incomplete layout may enter the simulator")
    first=entry(n,"flexed",protocol=study)
    trace=folder/"flexed/private/robot/model_calls.jsonl"
    with trace.open() as f:
        signal=opening(json.loads(f.readline()))
    if not signal:
        raise ValueError("Unmeasured signal")
    papers={m:entry(n,m,protocol=study) for m in PAPERS}
    signatures={m:digest(folder/m/"digests.json") for m in ARM}
    return (cfg,menus,first,platform,stops,papers),SimulatedOpening(signal[1]),signatures


def cell(job):
    global PROC
    k,mask,fixture,clock,name=job
    data,signal,_=programs(k)
    if name=="typefly" and PROC is None:
        PROC=engine()
        Finalize(None,PROC.close,exitpriority=10)
    # Only the first TLS measurement is new. Feature extraction, camera,
    # interpreters, validators, actions, future readings and clock profiles
    # are exactly those of the existing seven-class event suite.
    def observed(source):
        if source!=k:
            raise ValueError("Cannot share signals between tasks")
        return signal
    with patch.object(original,"signal",observed):
        return dict(original.trial(job,PROC,table={k:data}),opening_from=ASSIGN[k])


def supported():
    """A missing first turn cannot be replaced by a historical program.

    A settled first-call timeout already makes the matched comparison
    impossible, even if one of its other arms has not yet started.
    """
    blocked={}
    for k,n in ASSIGN.items():
        for m in ("flexed",)+PAPERS:
            ep=BASE/study(n)["id"]/m
            if not (ep/"digests.json").exists():
                continue
            name="private/robot/model_calls.jsonl"
            if digest(ep/name)!=read(ep/"digests.json")[name]:
                raise ValueError("Changed first request")
            first=lines(ep/name)[0]
            if first.get("error") and not first.get("output"):
                if (first["logical_job_attempt"]!=1 or first["error"]["code"]!="timeout"
                        or first["input"]["authorized_task"]!=study(n)["instruction"]):
                    raise ValueError("Unresolved first request")
                blocked[k]=(m,digest(ep/"digests.json"))
                break
    eligible=tuple(k for k in SOURCES if k not in blocked)
    if not eligible or any((BASE/study(ASSIGN[k])["id"]/m/"digests.json").is_file() is False
                       for k in eligible for m in ARM):
        raise ValueError("A matched layout is still open")
    return eligible,blocked


def fingerprint(subset,blocked):
    from hashlib import sha256
    body=[Path(__file__),Path("docs/FLEXED_V8_MISSION_TRANSFER.md"),
        Path("scripts/flexed_v8_integrated_trials.py"),Path("scripts/flexed_v8_program_control.py"),
        Path("scripts/flexed_v8_mixed_compare.py"),Path("scripts/flexed_v8_live_slots.py")]
    if (digest(body[1])!=LOCK or not registered()
            or admission(list(positions()))["sealed"]<4*len(subset)+len(blocked)):
        raise ValueError("Not fully sealed")
    seals=[programs(k)[2][m] for k in subset for m in ARM]+[v[1] for v in blocked.values()]
    return sha256("".join(seals+[digest(p) for p in body]).encode()).hexdigest()


def run(target,resume):
    start=perf_counter()
    subset,blocked=supported()
    key=fingerprint(subset,blocked)
    agenda=list(tasks(subset))
    print("eligible tasks",subset,"unavailable first turns",list(blocked),flush=True)
    previous=lines(target) if resume else []
    if (len(previous)>len(agenda) or any(x["build"]!=key for x in previous)
        or [identity(d) for d in previous]!=agenda[:len(previous)]):
        raise ValueError("Different transfer prefix")
    if len(previous)==len(agenda):
        return
    with get_context("fork").Pool(2) as pool:
        loaded=perf_counter()
        with target.open("a" if resume else "x") as stream:
            for p,r in enumerate(pool.imap(cell,agenda[len(previous):],chunksize=9),len(previous)):
                if identity(r)!=agenda[p] or r["actual_requests"]:
                    raise ValueError("Wrong intervention or external service")
                print(json.dumps(dict(r,build=key),allow_nan=False),file=stream,flush=True)
                if (p+1)%300==0:
                    print("completed",p+1,flush=True)
    stop=perf_counter()
    with Path(str(target)+".times").open("a") as f:
        print(json.dumps(dict(build=key,rows=len(agenda)-len(previous),init=loaded-start,
              wall_s=stop-start,run_s=stop-loaded,signature=digest(target))),file=f)


def evaluate(target,prefix):
    data=lines(target)
    times=lines(Path(str(target)+".times"))
    subset,blocked=supported()
    if (digest(target)!=times[-1]["signature"] or fingerprint(subset,blocked)!=times[-1]["build"]
            or any(not v.get("build")
           or v["build"]!=times[-1]["build"] or v["opening_from"]!=ASSIGN[v["task"]] for v in data)):
        raise ValueError("Incomplete or changed mission")
    observable=list(controls(data,schedule=lambda:tasks(subset)))
    save(prefix,"COVERAGE",[dict(task=k,new_layout=n,planned=len(list(tasks((k,)))),
        run=sum(r["task"]==k for r in data),missing_first=blocked.get(k,("",))[0])
        for k,n in ASSIGN.items()])
    summary=list(compare(data,modes=TYPES,reverse=()))
    for v in summary:
        v["new_layout"]=ASSIGN.get(v["task"],0)
    copy=[r for r in summary if r["clock"]=="all" or (r["weight"]=="design" and r["task"]==0)]
    save(prefix,"TRANSFERS",copy)
    save(prefix,"RUNTIME",times)
    print("simulated",Counter((v["arm"],v["complete"]) for v in data),
          "unexplained initial variation",sum(r["without_overrun"]>1 for r in observable))
    print("failed",Counter((r["task"],r["arm"],r.get("reason","")) for r in data if not r["complete"]).most_common(8))
    for v in summary:
        if v["weight"]=="design" and v["clock"]=="all" and v["task"]==0:
            print(v["arm"],v["delivered"],round(v["total_s"],3),v["missing"],v["sparse"],v["clipped"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("target",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--read",type=Path)
    args=parser.parse_args()
    if args.read:
        evaluate(args.target,args.read)
    else:
        run(args.target,args.resume)
