"""Recover true prior service contexts from sealed history. No job is submitted."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import islice
from pathlib import Path

from research.flexed_v8.panel_timing import typed
from research.flexed_v8.stream_evidence import trace,mark
from research.flexed_v8.repaired_reference import canonical
from scripts.flexed_v8_stage_bank import (HISTORY,root,TEMPLATES,ARM,trial,controls,instruction,
                                          sequences,layout_checks,assemble,lines,read)
from scripts.flexed_v8_notice_history import snapshots,FULL,SOURCES
from scripts.flexed_v8_duty_effect import prior,support
from scripts.flexed_v8_context_measure import save

ORDER=("S1","S2","S3","S4")


def signatures():
    mapping={}
    for _,n in TEMPLATES:
        sensor=controls(trial(n))["inspection"]
        if not getattr(sensor,"single_target",False):
            mapping[instruction(sensor)]=sensor.name("S1")
    return mapping


def inputs(folder,arm,sample,shape,match):
    store=folder/arm/"private/robot"
    jobs=lines(store/"model_calls.jsonl")
    receipts={v["call"]:v for v in lines(store/"scheduler.jsonl") if v["event"]=="receipt"}
    tags=[]
    for v in sample[:len(shape["observations"])]:
        joint=[i for i,job in enumerate(jobs,1)
            if [q["view"] for q in job["input"].get("question_photos",())]==v["views"]
            and job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]==v["duration"]
            and job.get("connection_phase_seconds",{}).get("submitted")==v["write_s"]
            and match.get(job["instructions_sha256"])==v["field"]]
        if len(joint)!=1:
            raise ValueError("Not a unique issued service")
        tags.extend(joint)
    s=jobs[tags[0]-1]["instructions_sha256"]
    return trace(jobs,receipts,tags,ORDER,width=len(sample[0]["views"]),signature=s)


def contexts(bank,match=None,*,authorized=None):
    sig=signatures() if match is None else match
    allowed=set(HISTORY+SOURCES) if authorized is None else set(authorized)
    listing=[]
    flags={}
    for row in bank["series"]:
        block=row["block"]
        n=FULL[int(block.split("-")[-1])]
        if n not in allowed:
            raise ValueError("Future measurement bank")
        folder=root(n)
        layout_checks(folder,read(folder/"registration.json")["config"])
        raw=[sequences(folder,a,sig) for a in ARM]
        original=assemble(raw,block)
        if canonical(original)!=canonical(row):
            raise ValueError("Different projection of the same trace")
        count=Counter()
        for arm,series in zip(ARM,raw):
            payload=assemble([series],block)
            if not payload:
                continue
            kind="each" if payload["each"] else "together"
            item,=payload[kind]
            index=count[kind]
            count[kind]+=1
            if item!=row[kind][index]:
                raise ValueError("Lost service order")
            c=inputs(folder,arm,series,item,sig)
            flags[block,kind,index]=c
            listing.append(dict(group=n,role=row["field"],arm=arm,shape=kind,
                   sensor=typed(item),initial_status=item["status"],services=" ".join(map(str,c.slots)),
                   prefix=c.valid,issued=c.size,why=c.reason,
                   detail_prompts=c.details,historical_prompts=c.stored))
        if any(count[k]!=len(row[k]) for k in ("each","together")):
            raise ValueError("Lost eligible or failed historical trace")
    return flags,listing


def bind(original,recovered,flags):
    if len(original["series"])!=len(recovered["series"]):
        raise ValueError("Changed historical denominator")
    result={}
    for r,s in zip(original["series"],recovered["series"]):
        if (r["block"]!=s["block"] or r["field"]!=s["field"] or
                r["disagreement"]!=s["disagreement"]):
            raise ValueError("Cannot replace a layout or detach a conflict")
        for kind in ("each","together"):
            used=set()
            for i,x in enumerate(s[kind]):
                choices=[j for j,old in enumerate(r[kind]) if j not in used and
                         x["duration"]==old["duration"] and x["write_s"]==old["write_s"] and
                         x["scope"]==old["scope"]]
                if len(choices)!=1:
                    raise ValueError("Uncertified recovery clock")
                j,=choices
                used.add(j)
                result[r["block"],kind,i]=flags[r["block"],kind,j]
            for j,old in enumerate(r[kind]):
                if j not in used:
                    # An earlier proof preserved this all-stored time only
                    # as adverse information. Never erase a live failure here.
                    context=flags[r["block"],kind,j]
                    if (not context.stored or kind!="together" or not s[kind] or
                        max(x["duration"][0] for x in s[kind])<old["duration"][0]):
                        raise ValueError("Dropped earlier downside")
    return result


def panels():
    name,before=next(islice(snapshots(),1,2))
    if name!="before-second":
        raise ValueError("Wrong historical boundary")
    flags,rows=contexts(before)
    old=prior()
    new=support(old)
    recovered=bind(before,new,flags)
    clean=mark(new["series"],recovered)
    return rows,{"old":old,"new":new,"strict":dict(new,series=clean)},recovered


def counts(variants):
    from research.flexed_v8.panel_timing import historical_pairs
    for label,bank in variants.items():
        for field in ("blocked","reading","box_count","cracked"):
            _,info=historical_pairs(bank["series"],field,4,uniform=True)
            yield dict(scenario=label,role=field,reason=info.pop("reject","eligible"),**info)


def pricing(banks):
    strict=dict(banks["new"],first_streams=dict(order=ORDER,series=banks["strict"]["series"]))
    return dict(banks,strict=strict)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    args.prefix.parent.mkdir(exist_ok=True,parents=True)
    listing,banks,_=panels()
    table=list(counts(banks))
    save(args.prefix,"RECORDS",listing)
    save(args.prefix,"COUNTS",table)
    print(len(listing),Counter((v["why"],v["sensor"]) for v in listing))
    for v in table:
        print(v["scenario"],v["role"],v["blocks"],v["reason"])
