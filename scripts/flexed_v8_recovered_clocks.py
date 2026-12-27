"""Recover evidence of actual reference questions after a rejected initial answer.

Reads only pre-cutoff instrument logs, photos, receipts and registration.
Does not use a later scene's outcomes, evaluation answers or success labels.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
from math import isfinite
from unittest.mock import patch
from statistics import median

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.panel_timing import typed
from research.flexed_v8.repaired_reference import Reference,signature,canonical
from scripts.flexed_v8_stage_bank import assemble,sequences,read_value,input_scope
from scripts.flexed_v8_mixed_history import read,robot,lines
from scripts.flexed_v8_notice_history import (FULL,ARM,records,history,changes,save,price,
                                              digest,filled,GROUPS,STAGES)
from research.flexed_v8 import panel_timing

LOCK="e17dd26daba12baf460a585444fe5317a47e2994291a4459645896b1cf261f5c"


def record_of(rows,name,schema,sites):
    found=[r for r in rows if isinstance(r,dict) and r.get("object_id")==name]
    if len(found)!=1:
        raise ValueError("Missing or conflicting returned fact")
    r,=found
    if set(r)!={"object_id","facts","evidence_image_id"} or not schema.fields(r,sites):
        raise ValueError("Untyped or qualified sensor record")
    return r["evidence_image_id"],r["facts"]


def validate_clocks(logs,receipts):
    if set(receipts)!=set(range(1,len(logs)+1)):
        raise ValueError("An issued service lacks a receipt")
    earliest=0.
    for j,c in enumerate(logs,1):
        t=c["dispatched_monotonic_seconds"]
        ret=c["return_monotonic_seconds"]
        write=c.get("connection_phase_seconds",{}).get("submitted")
        end=receipts[j]["t"]
        if (not all(type(v) in (float,int) and isfinite(v) for v in (t,ret,write,end))
                or not earliest<=t<ret<=end or not 0<=write<ret-t<=48.):
            raise ValueError("Unknown or contradictory service clock")
        earliest=end


def issued(folder,entry,schema,task,sites,logs,events):
    first=[]
    resolved=[]
    sources=[]
    clocks=[]
    writes=[]
    values=[]
    receipts={v["call"]:v for v in events if v["event"]=="receipt"}
    if len(receipts)!=sum(v["event"]=="receipt" for v in events):
        raise ValueError("Duplicate receipt")
    validate_clocks(logs,receipts)
    clarification=read_instruction(schema)+" 仅补核上一次缺失的读数。均为原始历史照片，按照片图号和工位核对，实际当前位置不代表拍摄位置。无法辨认则保留未知。"
    clarify=sha256(clarification.encode()).hexdigest()
    if any(c.get("error") or c["model"]!="gpt-6.1-terra" or c["reasoning_effort"]!="medium"
           for c in logs):
        raise ValueError("A real error remains on this trajectory")
    if any(r["violations"] or r["conflict"] for r in receipts.values()):
        raise ValueError("Conflicting evidence")
    epoch=None
    for j,c in enumerate(logs,1):
        payload=c["input"]
        context=payload.get("records",[])
        if context:
            seen=set()
            for row in context:
                key=row["object_id"]
                if key in seen or key not in sites[:len(sources)]:
                    raise ValueError("Unexpected earlier observation")
                seen.add(key)
                k=sites.index(key)
                if record_of(context,key,schema,sites)!=(sources[k][0],{schema.name(key):values[k]}):
                    raise ValueError("Prior observation changed")
        qs=payload.get("question_photos")
        if not qs:
            if receipts[j].get("accepted") and (
                    c["instructions_sha256"]!=logs[0]["instructions_sha256"] or
                    set(c["output"])!={"records","xml"} or input_scope(payload)!="controller"):
                raise ValueError("Unexpected controller recovery")
            continue
        if len(qs)!=1:
            raise ValueError("Unexpected packet shape")
        q,=qs
        name=q["view"]
        if name in sites[:len(first)]:
            pos=sites.index(name)
            live=payload.get("current_image_id")==q["image_id"]
            if not live:
                marks=[m for m in events if m["event"]=="clarify-existing" and m["call"]==j]
                if (len(marks)!=1 or marks[0]["previous"]!=first[pos] or j!=first[pos]+1
                        or marks[0]["views"]!=[name] or marks[0]["sources"]!=[q["image_id"]]
                        or not receipts[j-1]["t"]<=marks[0]["t"]<=c["dispatched_monotonic_seconds"]
                        or "current_image_id" in payload or set(c["output"])!={"records"}):
                    raise ValueError("Unlinked recheck")
            if (q!=logs[first[pos]-1]["input"]["question_photos"][0] or
                    c["instructions_sha256"]!=(signature(schema) if live else clarify)
                    or shown_ids(payload)!=[q["image_id"]] or input_scope(payload)!="instrument"
                    or c["image_sha256"]!=[sources[pos][1]] or len(c["output"]["records"])!=1
                    or payload["authorized_task"]!=task or payload["geometry"]["station"]!=name
                    or record_of(c["output"]["records"],name,schema,sites)!=(sources[pos][0],{schema.name(name):values[pos]})):
                raise ValueError("Reacquisition changes the reference")
            continue
        if (len(first)>=4 or name!=sites[len(first)] or q["object_id"]!=name
                or q["field"]!=schema.name(name) or c["instructions_sha256"]!=signature(schema)
                or input_scope(payload)!="instrument" or payload["authorized_task"]!=task
                or payload["geometry"]["station"]!=name or payload.get("current_image_id")!=q["image_id"]
                or shown_ids(payload)!=[q["image_id"]] or len(c["image_sha256"])!=1):
            raise ValueError("Unmatched first encounter")
        if len(payload.get("records",()))!=len(values):
            raise ValueError("Changed context size")
        token=q["image_id"]
        if not token.startswith("onboard_") or not token[8:].isalnum():
            raise ValueError("Invalid attachment")
        meta=read(robot(folder,token+".json"))
        if epoch is None:
            epoch=meta["epoch"]
        sha=digest(robot(folder,token+".jpg"))
        if (meta["epoch"]!=epoch or meta["key"]!=name or meta["sha256"]!=sha
                or c["image_sha256"]!=[sha] or not 0<=meta["camera_begin"]<=meta["received"]
                <=c["dispatched_monotonic_seconds"]):
            raise ValueError("Missing or changed photograph")
        readings=c["output"]["records"]
        supplied=record_of(readings,name,schema,sites)
        if len(readings)!=1 or supplied[0]!=token:
            raise ValueError("Initial reading must already be present")
        value,_=read_value(name,q["field"],readings[0])
        if value is None:
            raise ValueError("Untyped measurement")
        first.append(j)
        sources.append((token,sha))
        clocks.append(c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"])
        writes.append(c["connection_phase_seconds"]["submitted"])
        values.append(value)
    if len(first)!=4 or first[-1]!=len(logs) or first[0]!=2:
        raise ValueError("Not all initial services actually happened")
    for i,(name,start,end) in enumerate(zip(sites,first,first[1:]+[len(logs)+1])):
        token,sha=sources[i]
        accepted=[]
        for j in range(start,end):
            c=logs[j-1]
            ack=receipts.get(j,{})
            if name not in ack.get("accepted",()):
                continue
            data=c["input"]
            ids=shown_ids(data)
            if (ids.count(token)!=1 or c["image_sha256"][ids.index(token)]!=sha
                    or token not in ack["source_ids"] or data.get("authorized_task")!=task
                    or ack["t"]<c["return_monotonic_seconds"] or ack.get("accepted")!=[name]
                    or end<=len(logs) and ack["t"]>logs[end-1]["dispatched_monotonic_seconds"]
                    or len(c["output"]["records"])!=1
                    or record_of(c["output"]["records"],name,schema,sites)!=(token,{schema.name(name):values[i]})):
                raise ValueError("Unverified recovery or different return")
            accepted.append(j)
        if not accepted:
            raise ValueError("A same-source correction is missing")
        resolved.append(accepted[0])
    extra=tuple(x["return_monotonic_seconds"]-x["dispatched_monotonic_seconds"]
                for j,x in enumerate(logs,1) if j>1 and j not in first)
    return dict(instruction=signature(schema),order=tuple(sites),prefix=canonical(entry),first=tuple(first),
                resolved=tuple(resolved),clocks=tuple(clocks),writes=tuple(writes),
                sources=tuple(v[1] for v in sources),readings=tuple(values),extra=extra,
                original_calls=len(logs)-1)


def connect(row,index,n):
    base,cfg,schema=records(n)
    traces=[sequences(base,k,{signature(schema):schema.name("S1")}) for k in ARM]
    if canonical(assemble(traces,row["block"]))!=canonical(row):
        raise ValueError("Changed earlier cohort")
    owners=[k for k,a in zip(ARM,traces) if a and a[0]["stage"]=="initial" and len(a[0]["views"])==1]
    folder=base/owners[index]
    w=issued(folder,row["each"][index],schema,cfg["instruction"],("S1","S2","S3","S4"),
             lines(robot(folder,"model_calls.jsonl")),lines(robot(folder,"scheduler.jsonl")))
    return owners[index],Reference(block=row["block"],field=row["field"],**w)


def recover(bank):
    """Use this exact chronological prefix. The issuer never gets a later block."""
    if digest(Path("docs/FLEXED_V8_REPAIRED_PROTOCOL.md"))!=LOCK:
        raise ValueError("Registered reference criteria changed")
    rows=[]
    projected=[]
    for row in bank["series"]:
        lookup={}
        for j,s in enumerate(row["each"]):
            if not typed(s) or s["status"]=="complete":
                continue
            n=FULL[int(row["block"].split("-")[-1])]
            report=dict(task=n,field=row["field"],entry=j+1,status=s["status"],initial=len(s["duration"]),
                        paired=bool(row["together"]))
            if s["status"]!="unresolved" or row["together"] or row["disagreement"]:
                reason="service-error" if s["status"]=="timeout" else "paired-or-conflicting"
                rows.append(dict(report,admitted=False,arm="",explanation=reason,
                       first_s=None,extra_s=None,additional=None,latest=None))
                continue
            arm,w=connect(row,j,n)
            lookup[j]=w
            rows.append(dict(report,admitted=True,arm=arm,explanation="downside-only",
                             first_s=sum(w.clocks),extra_s=sum(w.extra),additional=len(w.extra),
                             latest=max(w.resolved)))
        projected.append(dict(row,recovered_reference=lookup) if lookup else row)
    return dict(bank,series=projected),rows


def decision(n,bank,clocks,stage,kind="observed"):
    """Give the reference either its first fixed program or the best per sample.

    'lost' assigns the entire remaining deadline to an uncertain continuation.
    This separate assumption cannot substitute for any actual reading.
    """
    frozen=panel_timing.difference
    assess=panel_timing.assess
    state={}
    compare=[]
    def clock(p,frame,*args,**kwargs):
        state.update(remaining=frame.seconds)
        return assess(p,frame,*args,**kwargs)
    def measured(x,y,legs,extra,loss):
        g,s=frozen(x,y,legs,extra,loss)
        direct=sum(x["duration"])+extra-sum(y["duration"])
        compare.append(s-direct)
        if x.get("status")=="reference-bound":
            if g>0.:
                raise ValueError("Credited an unresolved reference")
            if kind=="lost":
                return -state["remaining"],s
        if kind=="stream":
            g=panel_timing.conditional_credit(s,loss)
            if x.get("status")=="reference-bound":
                g=min(g,0.)
        return g,s
    def inspect(q,args):
        state.setdefault("remaining",None)
        state.update(repaired=q.get("recovered_references",0),matched=q.get("blocks",0),
                     clean=q.get("clean_stress_s"),augmented=q.get("augmented_stress_s"),
                     worst_count=min((v["gain_s"] for v in q.get("common_release",{}).values()),default=None),
                     outcome=q["why"],full=q.get("transport_s"),fallback=q.get("wide_fallback"),
                     paired_bound=q.get("scores",{}).get("together",{}).get("gain_s"))
    options=dict(reference_stress=True,count_matched_tail=True,worst_tail_fallback=True)
    with patch.object(panel_timing,"difference",measured),patch.object(panel_timing,"assess",clock):
        result=price(n,bank,clocks,flags=options,inspect=inspect)
    return dict(stage=stage,task=n,case=kind,width=result["width"],**state,comparisons=len(compare),
                smallest_gap=min(compare,default=None),largest_gap=max(compare,default=None),
                direct_preferred=sum(d>1e-9 for d in compare))


def crossover(stages,updates):
    clocks=filled()[1]
    for tag,bank in stages:
        support,_=recover(changes(bank,updates,"checked"))
        for n in GROUPS:
            row=decision(n,support,clocks,tag)
            yield row
            if row["comparisons"]:
                yield decision(n,support,clocks,tag,"stream")
            if row["repaired"]:
                yield decision(n,support,clocks,tag,"lost")


def physical(directory):
    from scripts.flexed_v8_bundle_results import key
    a,b=(lines(directory/("flow%02d.jsonl"%k)) for k in (1,2))
    if [key(x) for x in a]!=[key(x) for x in b] or len(b)!=490:
        raise ValueError("Paired clock probe out of order")
    for row,after in zip(a,b):
        changed=any(row[k]!=after[k] for k in ("observed","legs","pending_actions"))
        if changed or row["clipped"] or after["clipped"]:
            yield dict(task=row["task"],mask=row["mask"],fixture=row["fixture"],clock=row["phase"],
                       changed=changed,old_clipped=row["clipped"],new_clipped=after["clipped"],
                       old_peak=row["peak_ms"],new_peak=after["peak_ms"],
                       old_cpu=row["cpu_ms"],new_cpu=after["cpu_ms"],
                       old_total=row["elapsed"],new_total=after["elapsed"],saving=row["elapsed"]-after["elapsed"])


def overhead(directory):
    for i,name in enumerate(("together","separate"),1):
        xs=lines(directory/("flow%02d.jsonl"%i))
        pause=[v for r in xs for g,v in r.get("collector",[]) if g==2]
        ordered=sorted(v["peak_ms"] for v in xs)
        yield dict(version=name,cells=len(xs),expired=sum(r["clipped"] for r in xs),
                  median=median(ordered),p95=ordered[int(.95*len(ordered))],max_ms=max(ordered),
                  sweeps=len(pause) if pause else None,peak_collection_ms=max(pause,default=None))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--review",action="store_true")
    args=p.parse_args()
    stages,updates,_=history()
    out=[]
    for k,v in stages:
        _,rows=recover(v)
        out.extend(dict(r,stage=k) for r in rows)
        print(k,len(rows),sum(x["admitted"] for x in rows))
    save(args.prefix,"SOURCES",out)
    if args.review:
        save(args.prefix,"QUOTES",crossover(stages,updates))
        save(args.prefix,"MISSED",physical(args.prefix.parent))
        save(args.prefix,"COSTS",overhead(args.prefix.parent))
