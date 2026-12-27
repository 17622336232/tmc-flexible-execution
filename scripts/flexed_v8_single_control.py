"""Terminal departure when observations from different cameras have been pooled."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import json

from scripts.flexed_v8_bundle_results import lines,digest,SEALED,key,CAMPUS,PHASES,save,design
from scripts.flexed_v8_bundle_control import plans,one
from scripts.flexed_v8_single_replay import history,controls
from research.flexed_v8 import single_pressure as pressure

LOCK="b2754c7ac4d42a48c31dec8c30e2b1f6bdde579507e30dc71a544a57377191ae"
FROZEN=Path("outputs/flexed-v8/bundle-01/trial01.jsonl")


def baseline():
    if (digest(Path("docs/FLEXED_V8_SINGLE_PROTOCOL.md"))!=LOCK or digest(FROZEN)!=SEALED):
        raise ValueError("Missing paired anchors")
    cohort=[v for v in lines(FROZEN) if v["task"] in (82,85,86) and v["arm"]=="automatic"]
    if len(cohort)!=180 or len({key(v) for v in cohort})!=len(cohort):
        raise ValueError("Changed comparison")
    return cohort


def params(p):
    (cfg,h,offer,model),stops,opt,papers=p
    past=history(h,dict(series=h["stage_series"]),cfg,controls(cfg)["inspection"])
    return ((cfg,past,offer,model),stops,dict(opt,exact_optional=True),papers)


def compare(cases,path):
    q={n:params(p) for n,p in plans().items() if n in (82,85,86)}
    previous=pressure.check
    with path.open("x") as out:
        for first in cases:
            n,m,f,t,a=key(first)
            log=[]
            def watch(*args,**kwargs):
                choice=previous(*args,**kwargs)
                if choice.get("exact_test"):
                    log.append(choice["exact_test"])
                return choice
            with patch.object(pressure,"check",watch):
                r=one(q[n],m,f,t,a)
            print(json.dumps(dict(r,task=n,arm=a,fixture=f,opinions=log),allow_nan=False),
                  file=out,flush=True)


def deltas(cases,changed):
    pop=design()
    if [key(v) for v in cases]!=[key(v) for v in changed]:
        raise ValueError("Incomplete pressure positions")
    known={}
    for a,b in zip(cases,changed):
        if (not a["complete"] or not b["complete"] or b["missing"] or b["thin"]
                or not b["reviewed"] or b["cancelled"] or len(b["opinions"])>1
                or any(b.get(k)!=a.get(k) for k in ("width","reported","observed","fields","calls"))):
            raise ValueError(("Control changed the question or evidence",key(a)))
        n,m,f,t,_=key(a)
        record=next(iter(b["opinions"]),{})
        drop=bool(record and record["recommendation"]=="W")
        if not (drop and a["P"]==b["P"]+1 or not drop and a["P"]==b["P"]):
            raise ValueError(("Unexplained launch",key(a)))
        label=n,m[:3],t
        # Last observation cannot enter this first decision.
        observed=(a["P"],b["P"],bool(record),record.get("recommendation"))
        if known.setdefault(label,observed)!=observed:
            raise ValueError("An unreturned value affected the optional launch")
        yield dict(task=n,clock=t,mask=m,fixture=f,weight=pop[n].count(m),
                   requested=int(m[-1]),tested=int(bool(record)),veto=int(drop),
                   earlier=record.get("anchor"),exact=record.get("paired"),
                   cost_ms=record.get("seconds",0.)*1000,old=a["elapsed"],new=b["elapsed"],
                   gain=a["elapsed"]-b["elapsed"],motion_saved=a["travel"]-b["travel"],
                   blocked_saved=a["wait"]-b["wait"],overlap_lost=a["overlap"]-b["overlap"],
                   questions=a["calls"],cancelled_advance=a["P"]-b["P"],lost_early=a["used"]-b["used"],
                   saved_shots=a["shots"]-b["shots"],clipped=b["clipped"])


def grouped(rows):
    for n in (82,85,86):
        for clock in ("all",*PHASES):
            for condition in ("all","unused","needed"):
                selected=[r for r in rows if r["task"]==n and clock in ("all",r["clock"])
                        and (condition=="all" or r["veto"] and (condition=="needed")==bool(r["requested"]))]
                if not selected:
                    continue
                def avg(k):
                    return sum(r[k]*r["weight"] for r in selected)/sum(r["weight"] for r in selected)
                yield dict(task=n,clock=clock,condition=condition,cells=len(selected),**{
                    k:avg(k) for k in ("old","new","gain","motion_saved","blocked_saved","overlap_lost",
                    "saved_shots","questions","veto","lost_early","cost_ms","clipped")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    a=baseline()
    path=args.prefix.with_suffix(".jsonl")
    if not args.read:
        compare(a,path)
    rows=list(deltas(a,lines(path)))
    save(args.prefix,"CELLS",rows)
    save(args.prefix,"TASKS",grouped(rows))
    print("Completed",len(rows),"veto",sum(v["veto"] for v in rows),"clipped",sum(v["clipped"] for v in rows))
