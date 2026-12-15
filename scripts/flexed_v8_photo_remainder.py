"""A separate, prospective amendment after an isolated transport timeout.

Neither the three sealed calls nor their registry or summary are written.
Only previously unopened slots from the exact earlier list can be used.
A second service interruption ends this calibration. No retries.
"""
from argparse import ArgumentParser
from pathlib import Path
import fcntl

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import lines,read
from research.flexed_v8.history import digest
from scripts.flexed_v8_mobile_pairs import issue
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_same_photos import (archive,check,registration,material,evaluate,CASES,ROOT)

REST=ROOT.parent/"split-photos-02"
PARENT="1a211d487fcd08f77e95b938045059b873ced948de98e3a31a9f7f73eba33f08"


def remaining():
    frozen=read(ROOT/"registration.json")
    if digest(ROOT/"registration.json")!=PARENT:
        raise ValueError("Wrong primary cohort")
    primary=check(frozen)
    order=frozen["order"]
    if (len(order)!=len(set(order)) or primary!=read(ROOT/"summary.json") or len(primary)!=3
            or sum(v["sends"] for v in primary)!=3 or primary[-1]["error"]!="timeout"
            or any(v["error"] for v in primary[:-1]) or len(order)!=16
            or {p.parent.name for p in ROOT.glob("*/start.json")}!=set(order[:3])
            or any((ROOT/key).exists() for key in order[3:])):
        raise ValueError("Not the isolated timeout or new starts found")
    return dict(parent=PARENT,prefix=digest(ROOT/"summary.json"),script=digest(Path(__file__)),
                model=frozen["model"],effort=frozen["effort"],max_sends=len(order)-3,order=order[3:],
                inputs={k:frozen["inputs"][k] for k in order[3:]},
                rule="No repeat or reordering. Stop at first new service error. Retain both phases separately.")


def audit(reg):
    if remaining()!=reg:
        raise ValueError("Tail registration changed")
    rows=[]
    stopped=False
    active=set()
    for slot in reg["order"]:
        f=REST/slot
        if stopped and not f.exists():
            continue
        if (stopped or read(f/"start.json")!={"registration":digest(REST/"registration.json")}
                or read(f/"digests.json")!={p.name:digest(p) for p in f.iterdir() if p.name!="digests.json"}):
            raise ValueError("Unverified slot")
        active.add(slot)
        stopped=(f/"failure.json").is_file()
        sends=lines(f/"sends.jsonl")
        calls=lines(f/"model_calls.jsonl")
        ref=reg["inputs"][slot]
        pic,=shown_ids(ref["data"])
        n,key=slot.split("-")
        n=int(n)
        _,group,_=archive(n)
        common=dict(group=n,view=key,group_correct=bool(evaluate(n,group.get("output"),key,pic)),
                    group_s=group["return_monotonic_seconds"]-group["dispatched_monotonic_seconds"])
        if stopped and not calls and not sends:
            rows.append(dict(common,single_correct=False,error=read(f/"failure.json")["kind"],sends=0))
            continue
        error=check_attempts(sends,calls,1)
        record,=calls
        if (len(sends)!=1 or bool(error)!=stopped or record["instructions_sha256"]!=ref["prompt"]
                or record["input"]!=ref["data"] or record["image_sha256"]!=ref["images"]
                or record["model"]!=reg["model"] or record["reasoning_effort"]!=reg["effort"]):
            raise ValueError("Different camera or model")
        response=record.get("output") or {}
        valid=(type(response) is dict and set(response)=={"records"} and type(response["records"]) is list
               and len(response["records"])==1 and evaluate(n,response,key,pic))
        rows.append(dict(common,sends=1,error=(record.get("error") or {}).get("code") or "",
                 seconds=record["return_monotonic_seconds"]-record["dispatched_monotonic_seconds"],
                 single_correct=bool(valid)))
    if (active!={p.parent.name for p in REST.glob("*/start.json")}
            or sum(row["sends"] for row in rows)>reg["max_sends"] or not rows):
        raise ValueError("Unexpected tail")
    return rows


def summary(primary,extra):
    records=primary+extra
    if len({(v["group"],v["view"]) for v in records})!=len(records):
        raise ValueError("Slot repeated")
    for n in CASES:
        rows=[r for r in records if r["group"]==n]
        if rows:
            print(n,len(rows),"positions",sum(r["group_correct"] for r in rows),"joint",
                  sum(r["single_correct"] for r in rows),"split",sum(bool(r["error"]) for r in rows),
                  "errors",round(rows[0]["group_s"],2),"joint seconds",
                  round(sum(r.get("seconds",0.) for r in rows),2),"attempted split seconds")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("register","run","verify"))
    arg=parser.parse_args()
    with (ROOT.parent/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if arg.mode=="register":
            spec=remaining()
            REST.mkdir(exist_ok=False)
            write(REST/"registration.json",spec)
            print(spec["order"],digest(REST/"registration.json"))
        else:
            reg=read(REST/"registration.json")
            if arg.mode=="run":
                issue(reg,REST,remaining,material)
            result=audit(reg)
            if arg.mode=="run":
                write(REST/"summary.json",result)
            elif result!=read(REST/"summary.json"):
                raise ValueError("Changed continuation assessment")
            summary(read(ROOT/"summary.json"),result)
