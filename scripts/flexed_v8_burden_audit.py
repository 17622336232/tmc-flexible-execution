"""Audit receipts by actual attachment role, before or after the pricing cutoff.

A charged confirmation has to reuse exactly the same images and questions.
A blocked answer with no such next call is an unresolved observation. It
does not estimate the price of a successful confirmation or of a new call.
"""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader
from math import isfinite
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mission_policy import load_data
from scripts.flexed_v8_mission_protocol import BASE,HOME,PACK_HASH,PLACES,digest
from scripts.flexed_v8_service_burden import SITES
from scripts.flexed_v8_stage_bank import ARM,layout_checks,lines,read,sequences,root
from scripts.flexed_v8_stream_sources import FULL,signatures
from scripts.flexed_v8_context_measure import save


def family(data):
    qs=data["question_photos"]
    ids=[q["image_id"] for q in qs]
    if (len(set(ids))!=4 or tuple(q["view"] for q in qs)!=SITES
           or shown_ids(data)!=ids or data.get("records")):
        raise ValueError("Unmatched first survey")
    if "current_image_id" not in data:
        return "stored"
    if data["current_image_id"]!=ids[-1]:
        raise ValueError("Not last-camera exposure")
    return "current"


def charged(first,following,events):
    if not any(t["event"]=="clarify-existing" and t.get("call")==3 for t in events):
        return None
    if (not following or first["image_sha256"]!=following["image_sha256"] or
            first["input"]["question_photos"]!=following["input"].get("question_photos") or
            first["return_monotonic_seconds"]>following["dispatched_monotonic_seconds"] or
            not isfinite(following["wall_seconds"]) or not 0<following["wall_seconds"]<=48):
        raise ValueError("Not an immediate, identical-evidence verification")
    return following["wall_seconds"]


def audit():
    p=HOME/"outbound-policy.json"
    if digest(p)!=PACK_HASH:
        raise ValueError("Changed pre-departure measurements")
    series=load_data(read(p))["base"]["first_streams"]["series"]
    bank={FULL[int(v["block"].split("-")[-1])]:v for v in series}
    match=signatures()
    for n in tuple(FULL)+tuple(PLACES):
        old=n in FULL
        folder=root(n) if old else BASE/("row-cross%02d"%n)
        layout_checks(folder,read(folder/"registration.json")["config"])
        for arm in ARM:
            src=folder/arm/"private/robot"
            jobs=lines(src/"model_calls.jsonl")
            if len(jobs)<2 or jobs[1]["instructions_sha256"] not in match:
                continue
            q=jobs[1]
            data=q["input"]
            qs=data.get("question_photos") or ()
            if len(qs)!=4 or not all(r["view"].startswith("S") for r in qs) or data.get("records"):
                continue
            initial=sequences(folder,arm,match)[0]
            if initial["scope"]!="instrument" or initial["stage"]!="initial":
                continue
            role=family(data)
            sched=lines(src/"scheduler.jsonl")
            receipts={t["call"]:t for t in sched if t["event"]=="receipt"}
            def received(i):
                r=receipts.get(i,{})
                return (r.get("accepted")==list(SITES) and not r.get("violations")
                    and not r.get("conflict") and set(shown_ids(data))<=set(r.get("source_ids",())))
            accepted=received(2)
            extra=charged(q,jobs[2] if len(jobs)>2 else None,sched)
            if accepted and extra is not None:
                raise ValueError("Redundant verification")
            used=[x for x in bank.get(n,{}).get("together",())
                  if x["duration"]==[initial["duration"]] and x["scope"]=="instrument"]
            if len(used)>1 or used and (role!="current" or not old):
                raise ValueError("Incorrect historical role or future leakage")
            priced=bool(used and used[0]["status"]=="complete")
            yield dict(era="historical" if old else "new",field=initial["field"],
                        shape=role,group=n,accepted=accepted,priced=priced,
                        restored=priced and not accepted,timeout=initial["status"]=="timeout",
                        confirmed=extra is not None and received(3),charge=extra)


def aggregate(entries):
    groups=defaultdict(list)
    for v in entries:
        groups[v["era"],v["field"],v["shape"]].append(v)
    for (era,field,shape),xs in sorted(groups.items()):
        row=dict(era=era,field=field,shape=shape,layouts=len(set(x["group"] for x in xs)),requests=len(xs))
        row.update({name:sum(int(x[name]) for x in xs)
                    for name in ("accepted","timeout","priced","restored","confirmed")})
        row.update(clarification=sum(x["charge"] is not None for x in xs),
                   extra_seconds=sum(x["charge"] or 0 for x in xs))
        yield row


def crossover(first,second):
    """Linear mixture of FIXED complete task calendars with a charged recheck.

    Probability here is a scenario axis. The two clocks are not a prior.
    """
    if not all(isfinite(x) for x in (first,second)) or first<=0 or second>=0:
        raise ValueError("No interior reversal")
    return first/(first-second)


def boundary(rows):
    ts={}
    for x in rows:
        if (x["weight"]!="design" or x["task"]!="83" or x["clock"]!="all"
                or x["arm"] not in ("flexed","deployed")):
            continue
        key=x["burden"],x["arm"]
        if key in ts or int(x["delivered"])!=16 or int(x["rows"])!=16:
            raise ValueError("Incomplete comparison")
        ts[key]=float(x["total_s"])
    lo,hi=(ts[k,"deployed"]-ts[k,"flexed"] for k in ("one-response","with-confirmation"))
    return dict(single_gain_s=lo,verified_gain_s=hi,break_even=crossover(lo,hi))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--read",type=Path,default=Path("docs/FLEXED_V8_BURDEN_TABLE.csv"))
    p.add_argument("--audit",type=Path)
    options=p.parse_args()
    with options.read.open() as f:
        print(boundary(DictReader(f)))
    if options.audit:
        items=list(aggregate(audit()))
        save(options.audit,"SHAPES",items)
        print(len(items),"shapes",sum(i["requests"] for i in items),"verified requests")
