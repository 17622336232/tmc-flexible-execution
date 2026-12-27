"""Train a probability of release exclusively on finished earlier camera readings."""
from collections import Counter
from functools import lru_cache
from math import isfinite
from time import perf_counter

from research.flexed_v8.panel_timing import typed
from research.flexed_v8.release_count import fit
from scripts.flexed_v8_stage_bank import (assemble,sequences,layout_checks,root,ARM,instruction,
                                            read,lines,digest)
from scripts.flexed_v8_notice_history import FULL
from scripts.flexed_v8_custody_control import CASES,setup,live,controls,visible


@lru_cache(None)
def first_send(n):
    """Only inspect reservation times, never any target answer or score."""
    times=[]
    for a in ARM:
        d=root(n)/a
        k="private/robot/sends.jsonl"
        if digest(d/k)!=read(d/"digests.json")[k]:
            raise ValueError("Incorrect target origin")
        times.append(lines(d/k)[0]["wall"])
    return min(times)


@lru_cache(None)
def layout(number,scope,field):
    site=root(number)
    config=read(site/"registration.json")["config"]
    layout_checks(site,config)
    earlier=[]
    finish=[]
    for name in ARM:
        arm=site/name
        history=arm/"private/robot"
        if not (history/"scheduler.jsonl").is_file():
            continue
        data=sequences(site,name,{scope:field})
        if not data:
            continue
        jobs=lines(history/"model_calls.jsonl")
        times=lines(history/"sends.jsonl")
        if len(jobs)!=len(times) or not times:
            raise ValueError("Missing service clock")
        for j,(service,stamp) in enumerate(zip(jobs,times),1):
            dt=service["return_monotonic_seconds"]-service["dispatched_monotonic_seconds"]
            if (j!=stamp["reservation"] or not 0<dt or not isfinite(dt)
                  or not isfinite(stamp["wall"]) or stamp["image_sha256"]!=service["image_sha256"]):
                raise ValueError("Inconsistent issued observation")
            finish.append(stamp["wall"]+dt)
        # Keep the entire completion before the cut, not only the first
        # reading. The same monotonic differences cancel across a reboot.
        recording=arm/"result.json"
        if digest(recording)!=read(arm/"digests.json")["result.json"]:
            raise ValueError("Changed phase clock")
        result=read(recording)
        finish.append(times[0]["wall"]+result["started"]+result["elapsed"]-
                      jobs[0]["dispatched_monotonic_seconds"])
        earlier.append(data)
    tag="observed-%03d"%number
    panel=assemble(earlier,tag)
    if not panel:
        return None
    ordered=[]
    partial=0
    other=0
    for raw in earlier:
        branch=assemble([raw],tag)
        if not branch:
            continue
        item,=branch["each"]+branch["together"]
        if not typed(item):
            other+=1
            continue
        if item["status"]!="complete":
            partial+=1
            continue
        views=tuple(k for q in raw[:len(item["duration"])] for k in q["views"])
        if len(views)!=4 or set(views)!={"S1","S2","S3","S4"}:
            raise ValueError("Incomplete camera mask")
        by=dict(zip(views,item["values"]))
        ordered.append(tuple(by[k] for k in sorted(by)))
    if panel["disagreement"] or len(set(ordered))>1:
        status="conflict"
    else:
        status="complete" if ordered else "unresolved"
    if status=="complete" and not all(len(q)==4 and None not in q for q in ordered):
        raise ValueError("Missing prototype")
    return dict(end=max(finish),status=status,partial=partial,other=other,confirmed=len(ordered),
                readings=ordered[0] if status=="complete" else None)


def role(n):
    cfg=setup(n)[0]
    return (live.controls if n>=81 else controls)(cfg)["inspection"]


def receipt_pattern(sensor,marks):
    """Observable release tests, as declared by the normal primary sensor."""
    if sensor.name("S1")=="reading":
        if sensor.single_target or any(type(x) is not bool for x in marks):
            raise ValueError("No comparable two-sided readings")
        return tuple(not x for x in marks)
    if any(not sensor.valid(sensor.first,x) for x in marks):
        raise ValueError("Wrong camera return")
    return tuple(sensor.matches(x) for x in marks)


def observations(sensor,cut):
    """Completed historical rows for a future task. No target index required."""
    if (getattr(sensor,"single_target",False) or getattr(sensor,"collective",False)
            or sensor.name("S1")=="reading" and "blocked" not in sensor.properties):
        return ()
    field=sensor.name("S1")
    matcher=instruction(sensor)
    data=[]
    for i in FULL:
        if i>cut:
            break
        row=layout(i,matcher,field)
        if row and row["status"]=="complete":
            data.append((str(i),receipt_pattern(sensor,row["readings"])))
    return tuple(data)


@lru_cache(None)
def training(n,future=False):
    sensor=role(n)
    field=sensor.name("S1")
    matcher=instruction(sensor)
    start=perf_counter()
    cutoff=first_send(n) if not future else float("inf")
    audit=[]
    positions=[]
    for i in FULL:
        if not future and i>=n:
            break
        data=layout(i,matcher,field)
        if not data:
            continue
        if data["end"]>=cutoff:
            raise ValueError("Historical release postdates assignment")
        marks=data["readings"]
        if marks is not None:
            labels=receipt_pattern(sensor,marks)
            positions.append((str(i),labels))
        audit.append(dict(template=n,prospective=future,source=i,kind=field,
                 state=data["status"],returned=data["confirmed"],incomplete=data["partial"],
                 different=data["other"],finished_before=not future and data["end"]<cutoff,
                 signed=sum(labels) if marks is not None else None))
    fit_start=perf_counter()
    price,loss=fit(positions)
    end=perf_counter()
    prefix=tuple(b=="1" for b in visible(n))
    note=dict(template=n,prospective=future,field=field,layouts=len(positions),
         method=price.method if price else "unsupported",
         conditional=price.probability(prefix) if price else None,
         marginal=price.marginal if price else None,fit_ms=1000*(end-fit_start),
         including_validation_ms=1000*(end-start))
    return price,note,loss,audit
