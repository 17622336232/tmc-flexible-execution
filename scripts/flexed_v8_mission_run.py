"""Read-only choice-label adapter for the frozen worker's postflight histogram.

The native worker runs unmodified in a clean child. Its single histogram
Counter cannot accept list-valued menus. If and only if that exception
occurred after the flight, preserve the worker log and finalise its original
inputs locally. Never retry a dispatched arm or alter the strict judgement.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import fcntl
import inspect
import json
from types import SimpleNamespace

from research.flexed_v8 import mobile_referee
from scripts import flexed_v8_row as row
from scripts.flexed_v8_mission_protocol import (BASE,HOME,PLACES,admission,digest,read,
         write,positions,study,registered,path,blocked_prior)
from research.flexed_v8.referee import lines

GRADER="9ebce1c07e44fec6089926e8ad07fbdf4eab2dfbdd7b14c73b26d3fb6d4a890e"


def label_counts(items):
    def label(item):
        if type(item) is str:
            return item
        if type(item) is list and all(type(k) is str for k in item):
            return json.dumps(item,ensure_ascii=False,separators=(",",":"))
        raise ValueError("Invalid selection label")
    return Counter(label(v) for v in items)


@contextmanager
def labels():
    """Local report process only. The child imports the original grader."""
    from pathlib import Path
    source=inspect.getsource(mobile_referee.score)
    if (digest(Path(mobile_referee.__file__))!=GRADER or source.count("Counter(")!=1
            or 'choices=dict(Counter(q["selected"] for q in decisions))' not in source
            or mobile_referee.Counter is not Counter):
        raise ValueError("Unexpected use of a reporting counter")
    mobile_referee.Counter=label_counts
    try:
        yield
    finally:
        mobile_referee.Counter=Counter


def recover():
    """Only seal the unique paid, completed prefix under the service lock."""
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        blocked_prior()
        registered()
        state=admission(list(positions()))
        item=state["upcoming"]
        if not item or item[2]!="active" or item[3]<1:
            raise RuntimeError("No finished work awaiting the histogram")
        n,m,_,used=item
        cfg=study(n)
        ep=BASE/cfg["id"]/m
        reg=ep.parent/"registration.json"
        saved=read(reg)
        trace=(ep/"worker.log").read_text().rstrip()
        if (not trace.endswith("TypeError: unhashable type: 'list'") or
                'choices=dict(Counter(q["selected"] for q in decisions))' not in trace
                or (ep/"digests.json").exists() or read(ep/"start.json")["registration"]!=digest(reg)
                or {k:v for k,v in saved.items() if k!="world"}!=row.registration(path(n),cfg)
                or not all((ep/p).is_file() for p in ("masks.json","result.json","simulation/result.json"))):
            raise RuntimeError("Not solely a postflight histogram error")
        from scripts.flexed_v8_report import check_attempts
        sends=lines(ep/"private/robot/sends.jsonl")
        jobs=lines(ep/"private/robot/model_calls.jsonl")
        if len(sends)!=len(jobs) or len(jobs)!=used:
            raise ValueError("Unresolved attempt")
        check_attempts(sends,jobs,cfg["per_arm"])
        sources={p:digest(ep/p) for p in ("start.json","worker.log","masks.json","result.json",
            "private/robot/model_calls.jsonl","private/robot/sends.jsonl","private/robot/scheduler.jsonl")}
        with labels():
            row.seal(ep,cfg)
        grade=read(ep/"grade.json")
        if (any(digest(ep/p)!=h for p,h in sources.items()) or grade["sends"]!=used
                or sum(grade["choices"].values())!=grade["eligible"]):
            raise ValueError("Unexpected reporting discrepancy")
        write(HOME/("counter-%d-%s.json"%(n,m)),dict(grader=GRADER,source=sources,
              arm=m,number=n,sealed=digest(ep/"digests.json"),calls=used,
              strict=grade["strict"],failures=grade["failures"],new_calls=0))
        print("sealed without new calls",n,m,used,grade["strict"],grade["elapsed_s"],flush=True)
        return grade


def run(n):
    row.check()
    blocked_prior()
    registered()
    cfg=study(n)
    home=BASE/cfg["id"]
    while True:
        state=admission(list(positions()))
        head=state["upcoming"]
        if not head or head[0]!=n:
            if all((home/m/"digests.json").exists() for m in cfg["order"]):
                return
            raise RuntimeError("A preceding complete layout is required")
        if not state["admitted"]:
            raise RuntimeError("A previous worker must first be reviewed")
        arm=head[1]
        opts=SimpleNamespace(config=path(n),mode="run",arms=1)
        try:
            # The original batch API retains the budget, subprocess, lock,
            # frozen code and interruption checks. No worker is patched.
            with labels():
                row.commands(opts,home)
        except RuntimeError as e:
            if "Worker failed. Preserve logs" not in str(e):
                raise
            recover()
        ep=home/arm
        if not (ep/"digests.json").exists():
            raise RuntimeError("Inspect interruption before moving forward")
        result=read(ep/"result.json")
        grade=read(ep/"grade.json")
        if (result.get("external") or result.get("error") or
                any(j.get("error") for j in lines(ep/"private/robot/model_calls.jsonl")) or
                set(grade["failures"])&row.CODES):
            print("inspect service or worker event before proceeding",n,arm,flush=True)
            return


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("seal","run"))
    parser.add_argument("--group",type=int,choices=PLACES)
    args=parser.parse_args()
    if args.mode=="seal":
        recover()
    elif args.group:
        run(args.group)
    else:
        parser.error("A new layout must be explicitly selected")
