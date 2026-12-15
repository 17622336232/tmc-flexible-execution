"""Relative physical and service intervals for four complete development tasks.

The public table is sufficient to reconstruct each action/receipt overlap.
No task response, asset value, image identifier, or absolute timestamp is
exported. Endpoint labels are just the public camera station names.
"""
from argparse import ArgumentParser
from csv import DictReader
from math import isclose
from pathlib import Path

from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_material_report import (
    read,lines,ARM,config,BASE,clock_data,record,public,verify_protocol,
    FORECAST_GROUPS,FORECAST_PROTOCOL,FORECAST_PUBLIC,RELEASE_GROUPS,RELEASE_PROTOCOL,RELEASE_PUBLIC,
    TRANSFER_GROUPS,TRANSFER_PROTOCOL,TRANSFER_PUBLIC)

SPANS=Path("docs/FLEXED_V8_FLIGHT_INTERVALS.csv")
VERSION="forecast-01"
TIMES=Path("docs/FLEXED_V8_FORECAST_CPU.csv")
LATER_SPANS=Path("docs/FLEXED_V8_RELEASE_FLIGHT_INTERVALS.csv")
LATER_TIMES=Path("docs/FLEXED_V8_RELEASE_CPU.csv")


def selection(release,transfer=False):
    if release and transfer:
        raise ValueError("Select just one version")
    if transfer:
        return (TRANSFER_PUBLIC,TRANSFER_GROUPS,"transfer-02",TRANSFER_PROTOCOL,
                Path("docs/FLEXED_V8_MIXED_FLIGHT_INTERVALS.csv"),Path("docs/FLEXED_V8_MIXED_CPU.csv"))
    if release:
        return RELEASE_PUBLIC,RELEASE_GROUPS,"release-01",RELEASE_PROTOCOL,LATER_SPANS,LATER_TIMES
    return FORECAST_PUBLIC,FORECAST_GROUPS,VERSION,FORECAST_PROTOCOL,SPANS,TIMES


def intervals(n,m):
    cfg=config(n)
    actual=record(n,m,selection(n in RELEASE_GROUPS,n in TRANSFER_GROUPS)[2])
    root=BASE/cfg["id"]/m
    jobs,actions,unfinished=clock_data(root)
    if unfinished:
        raise ValueError("Unclosed flight")
    start=read(root/"result.json")["started"]
    calls=lines(root/"private/robot/model_calls.jsonl")
    def span(t):
        return round(t-start,6)
    for first,last,kind,key in sorted(jobs+actions):
        slot=station=written=role=question=""
        if kind=="model":
            job=calls[key-1]
            slot=key
            question=len(job["input"].get("question_photos") or ())
            role="start" if key==1 else ("read" if question else "controller")
            if job.get("error"):
                role="failed"
            submitted=job.get("connection_phase_seconds",{}).get("submitted")
            if submitted is not None:
                written=span(first+submitted)
        else:
            station="R" if key.startswith(("via-","home-leg-")) else key
            if station not in {"H","R",*("S%d"%i for i in range(1,5)),*("D%d"%i for i in range(1,5))}:
                raise ValueError("Unknown public pose")
        yield dict(group=n,method=m,passed=actual["passed"],elapsed_s=actual["elapsed_s"],
                   start=span(first),end=span(last),kind=kind,station=station,call=slot,
                   role=role,camera_count=question,local_write=written)


def measures(rows):
    groups={(str(r["group"]),r["method"]) for r in rows}
    if len(groups)!=1 or not rows:
        raise ValueError("No single flight")
    body=[r for r in rows if r["kind"]!="model"]
    calls=[r for r in rows if r["kind"]=="model"]
    end=float(rows[0]["elapsed_s"])
    for spans in (body,calls):
        last=0.
        for r in spans:
            a,b=float(r["start"]),float(r["end"])
            if not last<=a<b<=end+.002 or float(r["elapsed_s"])!=end:
                raise ValueError("Overlapping or unclocked resource")
            last=b
            if r["local_write"]!="" and not a<=float(r["local_write"])<=b:
                raise ValueError("Out-of-order local write")
    def total(spans):
        return sum(float(r["end"])-float(r["start"]) for r in spans)
    crossing=sum(max(0.,min(float(a["end"]),float(b["end"]))-max(float(a["start"]),float(b["start"])))
                 for a in body for b in calls)
    physical=total(body)
    blocked=total(calls)-crossing
    return dict(wall=end,physical=physical,overlap=crossing,wait=blocked,other=end-physical-blocked,
                attempts=len(calls),failed=sum(r["role"]=="failed" for r in calls),
                service=total(calls),photos=sum(r["kind"]=="photo" for r in body))


def validate(table,flights):
    expected={(int(r["group"][-2:]),r["method"]) for r in flights}
    if {(int(r["group"]),r["method"]) for r in table}!=expected or len(flights)!=len(expected):
        raise ValueError("Mismatched flight list")
    for original in flights:
        scope=[r for r in table if int(r["group"])==int(original["group"][-2:])
               and r["method"]==original["method"]]
        if any(str(r["passed"])!=str(original["passed"]) for r in scope):
            raise ValueError("Changed pass/fail")
        stats=measures(scope)
        for k,col in (("wall","elapsed_s"),("physical","body_s"),("service","service_s"),
                      ("overlap","overlap_s"),("wait","wait_s"),("other","other_s"),
                      ("attempts","dispatched"),("failed","failed_calls"),("photos","shots")):
            if not isclose(stats[k],float(original[col]),abs_tol=.00005):
                raise ValueError("Disagreement in "+col)


def before_delegation(calls,grade):
    """The first transport failed before any plan, flight or scheduling."""
    return (len(calls)==1 and not calls[0].get("output") and
            (calls[0].get("error") or {}).get("code")=="timeout" and
            (calls[0].get("error") or {}).get("type")=="TransportError" and
            set(calls[0].get("connection_phase_seconds") or {})=={"connecting"} and
            grade.get("strict") is False and grade.get("calls")==grade.get("sends")==1 and
            grade.get("compute_s")==grade.get("advances")==grade.get("movement_s")==0 and
            grade.get("route")==[] and grade.get("choices")=={} and
            {"timeout","failed-request"}<=set(grade.get("failures",())))


def local_check_samples(n):
    from research.flexed_v8.history import digest
    cfg=config(n)
    path=BASE/cfg["id"]/"flexed"
    ledger=path/"private/robot/scheduler.jsonl"
    sealed=read(path/"digests.json")
    key=str(ledger.relative_to(path))
    if not ledger.exists() and key not in sealed:
        inputs=("private/robot/model_calls.jsonl","grade.json")
        if (all(digest(path/k)==sealed.get(k) for k in inputs) and
                before_delegation(lines(path/inputs[0]),read(path/inputs[1]))):
            return
        raise ValueError("Unexplained missing action log")
    if digest(ledger)!=sealed.get(key):
        raise ValueError("Changed action log")
    for index,event in enumerate(lines(ledger)):
        if "compute_s" not in event:
            continue
        stage="offer" if event["event"]=="pair-delegation" else event.get("stage","other")
        if event["event"] not in ("selection","pair-delegation") or stage not in {"offer",
                "grouping","pending","after-shutter","receipt-exchange","released-order","remaining","other"}:
            raise ValueError("Unrecognized computation")
        yield dict(group=n,check=index,stage=stage,ms=round(1000*event["compute_s"],7),
                   limit_ms=cfg["policy"]["compute_ms"])


def percentiles(rows):
    from math import ceil
    a=sorted(float(r["ms"]) for r in rows)
    return dict(count=len(a),median=a[ceil(len(a)*.5)-1],p95=a[ceil(len(a)*.95)-1],
                p99=a[ceil(len(a)*.99)-1],maximum=max(a),late=sum(
                    float(r["ms"])>float(r["limit_ms"]) for r in rows))


def check_cpu(times,flights):
    for r in flights:
        if r["method"]!="flexed":
            continue
        n=int(r["group"][-2:])
        v=[x for x in times if int(x["group"])==n]
        if len(v)!=int(r["calculations"]) or len(set(x["check"] for x in v))!=len(v):
            raise ValueError("Missing or repeated timing")
        # The scheduler subtotal is included in, not added to, mission time.
        if (not isclose(sum(float(x["ms"]) for x in v),float(r["decision_ms"]),abs_tol=.00002) or
                v and not isclose(max(float(x["ms"]) for x in v),float(r["max_check_ms"]),abs_tol=.00001)):
            raise ValueError("Calculation outside the reported decision clock")


def load(path=None,*,release=False,transfer=False):
    file,ids,version,_,default,_=selection(release,transfer)
    path=path or default
    with path.open(newline="") as src:
        rows=list(DictReader(src))
    flights=public(file,ids,version)
    validate(rows,flights)
    return rows,flights


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--build",action="store_true")
    p.add_argument("--release",action="store_true")
    p.add_argument("--transfer",action="store_true")
    args=p.parse_args()
    file,ids,version,signature,spans,timings=selection(args.release,args.transfer)
    if args.build:
        verify_protocol(ids,signature)
        data=[r for n in ids for m in config(n)["order"] for r in intervals(n,m)]
        validate(data,public(file,ids,version))
        cpu=[v for n in ids for v in local_check_samples(n)]
        check_cpu(cpu,public(file,ids,version))
        save_table(spans,data)
        save_table(timings,cpu)
    data,flights=load(release=args.release,transfer=args.transfer)
    print("Matched",len(data),"actions and requests in",len(flights),"flights")
    with timings.open(newline="") as f:
        times=list(DictReader(f))
    check_cpu(times,flights)
    print("Per check, ms",percentiles(times))
