"""Compute comparable prefix bounds. Do not charge mandatory rechecks twice."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
from research.flexed_v8.panel_timing import typed,service_span
from research.flexed_v8.stream_evidence import lower_span
from scripts.flexed_v8_stream_sources import panels,root,read,lines,ORDER,save,FULL,layout_checks
from scripts.flexed_v8_stage_bank import digest


def physical(n,arm,group):
    """Actual intervals between exposure completions in the group program."""
    folder=root(n)/arm
    raw=folder/"private/flight/flight.jsonl"
    if read(folder/"digests.json").get("private/flight/flight.jsonl")!=digest(raw):
        raise ValueError("Unsealed physical clock")
    frames=lines(raw)
    jobs=lines(folder/"private/robot/model_calls.jsonl")
    job=jobs[1]
    views=job["input"]["question_photos"]
    if (tuple(x["view"] for x in views)!=ORDER or job["input"]["current_image_id"]!=views[-1]["image_id"]
            or job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]!=group["duration"][0]):
        raise ValueError("Group time belongs to another program")
    ends=[r for r in frames if r["event"]=="camera_end" and r["key"]!="H"
                            and r["t"]<=job["dispatched_monotonic_seconds"]]
    if tuple(v["key"] for v in ends)!=ORDER:
        raise ValueError("Not a continuous front sequence")
    for image,sha,e in zip(views,job["image_sha256"],ends):
        meta=folder/"private/robot"/(image["image_id"]+".json")
        frame=read(meta)
        if (frame["sha256"]!=sha or e["key"]!=frame["key"] or
                read(folder/"digests.json").get(str(meta.relative_to(folder)))!=digest(meta) or
                not 0<=e["t"]-frame["received"]<.1):
            raise ValueError("Wrong image, release time or order")
    return tuple(y["t"]-x["t"] for x,y in zip(ends,ends[1:]))


def paired(recovered,listing,flags):
    for row in recovered["series"]:
        n=FULL[int(row["block"].split("-")[-1])]
        singles=[(i,x) for i,x in enumerate(row["each"]) if typed(x)]
        grouped=[(j,y) for j,y in enumerate(row["together"]) if typed(y)]
        if not singles or not grouped:
            continue
        for j,y in grouped:
            c=flags[row["block"],"together",j]
            owners=[x["arm"] for x in listing if x["group"]==n and x["shape"]=="together"
                    and x["sensor"] and not x["historical_prompts"]]
            matches=[m for m in owners if same_clock(root(n)/m,y)]
            if len(matches)!=1 or c.size!=1 or not c.exact or y["status"]!="complete":
                raise ValueError("No traceable current-frame comparator")
            arm,=matches
            legs=physical(n,arm,y)
            for i,x in singles:
                prefix=flags[row["block"],"each",i]
                w=1./(len(singles)*len(grouped))
                complete=x["status"]=="complete"
                if complete:
                    observed=service_span(x,legs)
                    bound=lower_span(x,legs,prefix.valid)
                    if bound>observed+1.e-6 or prefix.exact and abs(bound-observed)>1.e-6:
                        raise ValueError("Invalid exposure bound")
                    lost=observed-bound
                    gain=observed-y["duration"][0]
                    limit=bound-y["duration"][0]
                else:
                    # Same no-positive-credit rule as the initial comparison.
                    if x["status"]!="timeout":
                        raise ValueError("Incomplete reference not priced")
                    observed=bound=lost=None
                    gain=limit=0.
                yield dict(group=n,role=row["field"],arm=arm,entry=i+1,
                     status=x["status"],weight=w,exact=prefix.exact and complete,
                     valid=prefix.valid,first=legs[0],second=legs[1],third=legs[2],
                     group_s=y["duration"][0],exposed_s=observed,prefix_s=bound,
                     unverified_s=lost,gain_s=gain,bound_s=limit)


def same_clock(folder,y):
    jobs=lines(folder/"private/robot/model_calls.jsonl")
    return (len(jobs)>=2 and
        jobs[1]["return_monotonic_seconds"]-jobs[1]["dispatched_monotonic_seconds"]==y["duration"][0])


def average(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["role"]].append(r)
    for role,points in sorted(by.items()):
        layouts={x["group"] for x in points}
        supported={x["group"] for x in points if x["exact"]}
        if any(abs(1.-sum(x["weight"] for x in points if x["group"]==n))>1.e-8 for n in layouts):
            raise ValueError("Unequal layout weighting")
        def calc(col):
            return sum(x[col]*x["weight"] for x in points)/len(layouts)
        yield dict(role=role,layouts=len(layouts),typed=len(points),exact=len(supported),
                   timeouts=sum(x["status"]=="timeout" for x in points),
                   transferred=calc("gain_s"),prefix_only=calc("bound_s"),
                   effect=calc("gain_s")-calc("bound_s"))


def recoveries():
    base=root(76)
    layout_checks(base,read(base/"registration.json")["config"])
    folder=base/"flexed/private/robot"
    jobs=lines(folder/"model_calls.jsonl")
    log=lines(folder/"scheduler.jsonl")
    known=set()
    start=jobs[1]["return_monotonic_seconds"]
    for number,v in enumerate(jobs[2:],3):
        r,=[q for q in log if q.get("call")==number and q["event"]=="receipt"]
        known.update(r["accepted"])
        site=v["input"]["geometry"]["station"]
        yield dict(service=number,view=site,front=site.startswith("S"),
                   service_s=v["return_monotonic_seconds"]-v["dispatched_monotonic_seconds"],
                   wall_s=v["return_monotonic_seconds"]-start,
                   bound=len(set(ORDER)&known))
        if set(ORDER)<=known:
            return
    raise ValueError("Not recovered")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    arg=parser.parse_args()
    records,banks,flags=panels()
    examples=list(paired(banks["new"],records,flags))
    items=list(average(examples))
    extra=list(recoveries())
    for k,tab in (("PAIRS",examples),("LIMITS",items),("REPAIR",extra)):
        save(arg.prefix,k,tab)
    for x in items:
        print(x)
