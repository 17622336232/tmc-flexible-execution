"""Actual write, flight, exposure, read, receipt and final use. Never a policy input."""
from argparse import ArgumentParser
from pathlib import Path
from research.flexed_v8.attachments import shown_ids
from scripts.flexed_v8_stream_sources import read,lines,root,ORDER,save
from research.flexed_v8.history import digest
from scripts.flexed_v8_notice_history import FULL

EXTRA=68
NEGATIVE=22
SELECTED=(55,62,63,69,79,85)


def retained(n):
    folder=root(n)/"flexed"
    signatures=read(folder/"digests.json")
    def checked(item,many=False):
        path=folder/item
        if digest(path)!=signatures[str(item)]:
            raise ValueError("Unsealed source")
        return (lines if many else read)(path)
    registration=root(n)/"registration.json"
    cfg=read(registration)["config"]
    if checked("start.json")["registration"]!=digest(registration):
        raise ValueError("Changed commission")
    calls=checked("private/robot/model_calls.jsonl",True)
    if "private/robot/scheduler.jsonl" not in signatures:
        g=checked("grade.json")
        if g["strict"] or len(calls)!=1 or g["sends"]!=1 or (
                folder/"private/robot/scheduler.jsonl").is_file():
            raise ValueError("Unexplained missing entry")
        return None
    decisions=checked("private/robot/scheduler.jsonl",True)
    selected=next((r for r in decisions if r["event"]=="selection" and r.get("stage")=="pending"
                   and r.get("at")=="S4" and r.get("incumbent",{}).get("group")==["S4"]),None)
    if selected:
        v=selected["incumbent"]
        facts=v["visible"]
        if set(facts)!=set(ORDER[:-1]) or v.get("batch") or not v.get("delayed"):
            return None
        known=["D"+k[1:] for k in ORDER[:-1] if facts[k] is True]
        if len(known)!=1 and n!=EXTRA:
            return None
        step=selected["step"]
    elif n==NEGATIVE:
        known=[]
        step=next(i for i,v in enumerate(calls,1) if v["input"]["geometry"]["station"]=="S4")
    else:
        return None
    g=checked("grade.json")
    report=checked("private/robot/report.json")
    v=calls[step-1]
    request=v["input"]
    wire=v.get("connection_phase_seconds",{}).get("submitted")
    end=v["return_monotonic_seconds"]
    span=None if wire is None else end-v["dispatched_monotonic_seconds"]-wire
    pre=[r for r in decisions if r.get("event")=="advance" and r.get("step")==step]
    exposed=[r for r in decisions if r.get("event")=="advance-photo" and r.get("step")==step]
    if (request["authorized_task"]!=cfg["instruction"] or
        any(x["model"]!="gpt-6.1-terra" or x["reasoning_effort"]!="medium" for x in calls)):
        raise ValueError("Different task or service")
    if selected and ([r["view"] for r in request["question_photos"]]!=["S4"]
                or (wire is not None and selected["t"]<v["dispatched_monotonic_seconds"]+wire-.001)):
        raise ValueError("Not the first qualifying write")
    if n==NEGATIVE:
        for q in pre:
            gate=next(e for e in decisions if e["event"]=="receipt" and
                      "S"+q["site"][1:] in e.get("accepted",()))
            if not gate["t"]<=q["sent"]<=q["t"]<end or q["site"]=="D4":
                raise ValueError("Unauthorized recheck in the old movement trace")
    elif pre and any(q["t"]>=end or not q.get("local_write") or q["t"]<q["local_write"] for q in pre):
        raise ValueError("Movement outside issued job")
    grade=g["evidence"]
    at_return=next((v["t"] for v in decisions if v["event"]=="receipt" and v["call"]==step),None)
    evidence=[]
    for value in report["records"]:
        site=value["object_id"]
        link=grade[site]
        identifier=value["evidence_image_id"]
        item=checked("private/robot/"+identifier+".json")
        physical=checked("private/flight/"+item["exposure"]+".json")
        index=link["call"]
        service=calls[index-1]
        ordinal=shown_ids(service["input"]).index(identifier)
        times=[q["t"] for q in decisions if q["event"]=="receipt" and q["call"]==index
               and site in q.get("accepted",())]
        if (item["exposure"]!=link["exposure"] or identifier!=link["source"]
               or site!=physical["key"] or item["key"]!=site
               or not item["sha256"]==physical["sha256"]==service["image_sha256"][ordinal]
                       ==digest(folder/"private/robot"/(identifier+".jpg"))
                       ==digest(folder/"private/flight"/(item["exposure"]+".jpg"))
               or item["received"]!=physical["received"] or len(times)!=1
               or sum(all(v.get(k)==value[k] for k in ("object_id","facts","evidence_image_id"))
                      for v in service["output"]["records"])!=1 or
               not item["received"]<=service["dispatched_monotonic_seconds"]<
                           service["return_monotonic_seconds"]<=times[0]):
            raise ValueError(("Unbound historical exposure",n,site))
        if site.startswith("D"):
            issued=service["dispatched_monotonic_seconds"]
            key="S"+site[1:]
            gate=next(q for q in decisions if q.get("event")=="receipt"
                      and q["call"]==grade[key]["call"] and key in q.get("accepted",()))
            if gate["t"]>issued:
                raise ValueError("Historical semantics before permission")
            evidence.append(dict(group=n,station=site,submission=index,
                         known_before=gate["t"]<v["dispatched_monotonic_seconds"],
                         exposure=int(item["exposure"].split("_")[-1]),
                         attached=int(identifier.split("_")[-1]),
                         photographed=item["received"]-end,read=issued-end,
                         approved=times[0]-end,delay=issued-gate["t"],
                         early=item["received"]<end,adopted=True))
    def show(x):
        return " ".join(v["site"] for v in x)
    row=dict(group=n,family=cfg["transfer"]["family"],step=step,
             class_name="restricted" if n==NEGATIVE else "multiple" if n==EXTRA else "paired",
             prior=" ".join(known),later="D4" in grade,
             passive_s=span,selected=selected["selected"] if selected else "-",
             options=" ".join(selected["alternatives"]) if selected else "-",
             launched=show(pre),shutter=show(exposed),
             started_before_write=sum(q["t"]<v["dispatched_monotonic_seconds"]+wire for q in pre),
             exposure_before_answer=sum(v["received"]<end for v in exposed),
             used_at_this_step=sum(any(int(z["exposure"].split("_")[-1])==entry["exposure"]
                           and z["received"]<end for z in exposed) for entry in evidence),
             saved=sum(q["event"]=="retained-material" for q in decisions),
             consumed=sum(q["event"]=="consumed-material" for q in decisions),
             strict=g["strict"],elapsed=g["elapsed_s"],wait=g["wait_s"],calls=g["sends"])
    bounds=[]
    if selected:
        for k,c in selected.get("checks",{}).items():
            bounds.append(dict(group=n,choice=k,ok=c["ok"],seconds=c.get("seconds"),
                 motion=c.get("motion"),sends=c.get("sends"),paths=c.get("paths"),
                 interruptions=c.get("interruptions"),reason=c["reason"]))
    return row,evidence,bounds


def history():
    totals=[]
    evidence=[]
    bounds=[]
    for n in range(1,88):
        if not (root(n)/"flexed/digests.json").is_file():
            if n in FULL:
                raise ValueError("Missing service history")
            continue
        out=retained(n)
        if out is not None:
            r,e,b=out
            totals.append(r)
            evidence+=e
            bounds+=b
    if tuple(r["group"] for r in totals if r["class_name"]=="paired")!=SELECTED:
        raise ValueError("Unanticipated source profile")
    return totals,evidence,bounds


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    args.prefix.parent.mkdir(exist_ok=True,parents=True)
    for tag,table in zip(("HISTORY","EVIDENCE","BUDGET"),history()):
        save(args.prefix,tag,table)
        print(tag,len(table))
