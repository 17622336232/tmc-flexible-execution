"""Scope transfer by the evidence protocol. No new observations or model calls."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_position_missions import (BASE,COLUMNS,FIXTURES,PHASES,digest,design,
                                     order,plans,prepare,run_case,calibrations)
from scripts.flexed_v8_stage_bank import root,layout_checks
from scripts.flexed_v8_history_refresh import block

HOME=BASE/"position-01"
SOURCE=HOME/"full01.jsonl"
SEAL="5ea3036f62ba537115e8bb47058d18e542c6666d05eb6753caa7a9c743eca562"
TASKS=(82,86)
ARM=("farthest","instrument","additional")
FIXED=("wait","prefetch","closest","farthest")
ALL=FIXED+("mean","adaptive","instrument","additional")
SIGNS=("0000","0001")


def camera_audit():
    for n,step,view in ((14,2,"S1"),(82,5,"S4"),(86,5,"S4")):
        path=root(n)
        layout_checks(path,read(path/"registration.json")["config"])
        log=path/"flexed/private/robot"
        jobs=lines(log/"model_calls.jsonl")
        v=jobs[step-1]
        q,=v["input"]["question_photos"]
        receipt,=[e for e in lines(log/"scheduler.jsonl")
                  if e["event"]=="receipt" and e["call"]==step]
        out=v["output"]
        item,=out["records"]
        if q["view"]!=view or q["image_id"]!=item["evidence_image_id"]:
            raise ValueError("Different evidence")
        yield dict(group=n,step=step,view=view,signature=v["instructions_sha256"][:12],
               matched_id=view==item["object_id"],accepted=view in receipt["accepted"],
               reading=" ".join(sorted(item["facts"])),extra_action="next_action" in out)


def from_previous():
    if digest(SOURCE)!=SEAL:
        raise ValueError("Unknown earlier result")
    base=lines(SOURCE)
    if list(order())!=[tuple(v[k] for k in COLUMNS) for v in base]:
        raise ValueError("Source jobs changed")
    def relevant(v):
        return v["task"] in TASKS and v["mask"] in SIGNS
    rows={tuple(v[k] for k in COLUMNS):v for v in base if relevant(v)}
    supported={tuple(v[k] for k in COLUMNS[:2]) for v in base if v["strategy"]=="adaptive"
               and any(q["kind"]=="quote" and q["position"].get("basis")=="same-visible-prefix"
                       for q in v["events"])}
    if supported!=set(product(TASKS,SIGNS)) or len(rows)!=400:
        raise ValueError("Wrong predeclared decision set")
    return rows


def keys():
    return (k for k in order(ARM) if k[0] in TASKS and k[1] in SIGNS)


def run(path,resume):
    data=from_previous()
    old=lines(path) if resume else []
    jobs=list(keys())
    if [tuple(v[k] for k in COLUMNS) for v in old]!=jobs[:len(old)]:
        raise ValueError("Transfer results out of order")
    if len(old)<len(jobs):
        base=plans()
        clocks=calibrations()[2]
        arms={(n,a):prepare(base[n],clocks,a) for n,a in product(TASKS,ARM)}
        with path.open("a" if resume else "x") as f:
            for job in jobs[len(old):]:
                n,m,g,t,a=job
                try:
                    row=run_case(arms[n,a],job)
                    ref=data[n,m,g,t,"adaptive"]
                    row.update(same_questions=row["observed"]==ref["observed"],
                               same_fields=(row["fields"],row["reported"])==(ref["fields"],ref["reported"]))
                except (ValueError,KeyError,RuntimeError,TimeoutError,AssertionError) as exc:
                    row=dict(dict(zip(COLUMNS,job)),complete=False,error=type(exc).__name__,
                             message=str(exc)[:150],actual_requests=0)
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
    out=lines(path)
    print(digest(path),len(out),Counter((r["strategy"],r["complete"]) for r in out))


def quote(r):
    values=[q["position"] for q in r.get("events",()) if q["kind"]=="quote"]
    if len(values)>1:
        raise ValueError("Duplicated decision")
    return values[0] if values else {}


def full(data,path):
    rows=lines(path)
    if list(keys())!=[tuple(v[k] for k in COLUMNS) for v in rows]:
        raise ValueError("Missing job")
    for r in rows:
        data[tuple(r[k] for k in COLUMNS)]=r
    match=defaultdict(list)
    for (n,m,g,t,a),r in data.items():
        if r["actual_requests"] or (t=="no-window" and quote(r)):
            raise ValueError("Unexpected request or departure")
        if r["complete"] and not (r["same_fields"] and r["elapsed"]<=720
                                  and r["calls"]<=14 and r["legs"][-1]=="H"):
            raise ValueError("Supposed completion with incomplete coverage")
        q=quote(r)
        match[n,t,a].append((m,g,q.get("selected",q.get("base","-")),r.get("position","-")))
    checks=[]
    for (n,t,a),items in match.items():
        if len(items)!=8:
            raise ValueError("Missing fixture or sign")
        checks.append(dict(task=n,phase=t,method=a,variants=len(set(x[-2:] for x in items)),
                           proposals=" ".join(sorted(set(x[-2] for x in items))),
                           departures=" ".join(sorted(set(x[-1] or "-" for x in items)))))
    return checks


def cost(r):
    return r["elapsed"] if r["complete"] else 720.


def tables(data):
    values=[]
    upper=[]
    for n in TASKS:
        masks=[s for s in design()[n] if s in SIGNS]
        for phase in ("all",*PHASES):
            clocks=PHASES if phase=="all" else (phase,)
            population=list(product(masks,FIXTURES,clocks))
            def rows(a):
                return [data[n,m,g,t,a] for m,g,t in population]
            fixed={a:mean(cost(r) for r in rows(a)) for a in FIXED}
            best=min(fixed,key=fixed.get)
            future=mean(min(cost(data[n,m,g,t,a]) for a in FIXED) for m,g,t in population)
            reference=mean(cost(r) for r in rows("adaptive"))
            upper.append(dict(task=n,clock=phase,reference=reference,best_fixed=best,seconds=fixed[best],
                        disclosed_future=future,over_fixed=fixed[best]-future,
                        over_preserve=reference-future))
            for a in ALL:
                q=rows(a)
                raw=[data[n,m,g,t,a] for m,g,t in product(SIGNS,FIXTURES,clocks)]
                def score(b):
                    return mean(cost(r) for r in q if r["mask"]==b)
                def measure(k):
                    return mean(r[k] for r in q) if all(r["complete"] for r in q) else None
                values.append(dict(task=n,clock=phase,method=a,count=len(raw),
                      success=sum(v["complete"] for v in raw),no_release=score(SIGNS[0]),
                      released=score(SIGNS[1]),capped=mean(cost(r) for r in q),
                      wait=measure("wait"),motion=measure("travel"),calls=measure("calls"),
                      charges_ms=measure("checks_ms"),stops=sum(bool(r.get("position")) for r in raw),
                      unsupported_sign=sum(quote(r).get("transfer")=="missing-observed-sign" for r in raw),
                      clipped=sum(r.get("clipped",0) for r in raw),
                      changed_questions=sum(not r.get("same_questions",False) for r in raw)))
    return values,upper


def verify(path,prefix):
    sources=list(camera_audit())
    if len({v["signature"] for v in sources})!=3 or block(14)!="layout-12":
        raise ValueError("Unrelated protocol")
    data=from_previous()
    checks=full(data,path)
    body,upper=tables(data)
    for key,records in (("SOURCE",sources),("CHECKS",checks),("UPPER",upper),("TOTAL",body)):
        save(prefix,key,records)
    print(len(checks),"mixed",sum(a["variants"]!=1 for a in checks))
    for v in body:
        if v["clock"]=="all":
            print(v["task"],v["method"],v["stops"],round(v["capped"],4),
                  v["unsupported_sign"],v["clipped"],v["changed_questions"])
    print(digest(path))


if __name__=="__main__":
    pa=ArgumentParser()
    pa.add_argument("path",type=Path)
    pa.add_argument("--resume",action="store_true")
    pa.add_argument("--report",type=Path)
    args=pa.parse_args()
    if args.report:
        verify(args.path,args.report)
    else:
        run(args.path,args.resume)
