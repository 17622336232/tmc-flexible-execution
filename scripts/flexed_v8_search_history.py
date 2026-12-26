"""What could actually have been known while a specific identity was pending?

Read only the issued user task, camera contract, witnessed observations,
submission clocks and the earlier scheduling journal. Never open a scene's
asset list, masks, or final score. Retain failed first measurements.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from research.flexed_v8.dual_sensor import TwoViews
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_stage_bank import HISTORY,input_scope,instruction
from scripts.flexed_v8_joint_protocol import ARM,BASE
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_cohort_report import save_table


def reader(sensor):
    return instruction(sensor)


def events(root,config,sensor,counts):
    seals=read(root/"digests.json")
    def verify(name):
        if digest(root/name)!=seals[name]:
            raise ValueError("Replaced receipt")
    for name in ("start.json","private/robot/model_calls.jsonl","private/robot/scheduler.jsonl"):
        if name!="start.json" and name not in seals and not (root/name).exists():
            continue
        verify(name)
    if digest(root.parent/"registration.json")!=read(root/"start.json")["registration"]:
        raise ValueError("Unbound mission")
    log=root/"private/robot"
    receipts={r["call"]:r for r in lines(log/"scheduler.jsonl") if r["event"]=="receipt"}
    seen=set()
    attempted=set()
    identities=set()
    hit=None
    eligible=True
    sites=tuple("S%d"%i for i in range(1,config["count"]+1))
    for i,call in enumerate(lines(log/"model_calls.jsonl"),1):
        data=call["input"]
        q=data.get("question_photos") or []
        f=receipts.get(i,{})
        accepted=f.get("accepted",[])
        shown=shown_ids(data)
        if (call["model"]!=config["model"] or call["reasoning_effort"]!=config["effort"]
                or len(shown)!=len(call["image_sha256"]) or len(set(shown))!=len(shown)):
            raise ValueError("Unrecognised type of flight")
        raw=call.get("output") or {}
        rows=raw.get("records") or []
        def witness(site,key):
            if key not in shown:
                raise ValueError("Absent photograph")
            meta=read(log/(key+".json"))
            for ext in (".json",".jpg"):
                verify("private/robot/"+key+ext)
            if (meta["key"]!=site or meta["image_id"]!=key or meta["received"]>call["dispatched_monotonic_seconds"]
                    or meta["sha256"]!=call["image_sha256"][shown.index(key)]
                    or meta["sha256"]!=digest(log/(key+".jpg"))):
                raise ValueError("Unbound observation")
        readings={}
        for k in set(accepted):
            rs=[(r,z) for r in rows if isinstance(r,dict) for site,z in sensor.fields(r,sites)
                if site==k and r.get("evidence_image_id") in shown]
            if len(rs)!=1:
                # Some ordinary turns provide their rows only in a report.
                # Do not infer the search phase of any later request.
                eligible=False
                continue
            row,z=rs[0]
            witness(k,row["evidence_image_id"])
            if f["t"]<call["return_monotonic_seconds"]:
                raise ValueError("Late measurement")
            readings[k]=z
        if f.get("conflict") or f.get("violations"):
            eligible=False
        if q:
            reason=None
            k=q[0]["view"]
            first=k in sites
            if not eligible:
                reason="ambiguous-prefix"
            elif hit and first:
                reason="after-match"
            elif k in attempted or k in seen:
                reason="repeat"
            elif len(q)!=1 or input_scope(data)!="instrument" or call["instructions_sha256"]!=reader(sensor):
                reason="other-input"
            elif not first and (not hit or k!="D"+hit[1:]):
                reason="unmatched-detail"
            if reason:
                counts[reason]+=1
            else:
                question=q[0]
                if (data["authorized_task"]!=config["instruction"] or k!=question["object_id"]
                        or question["field"]!=sensor.name(k) or shown!=[question["image_id"]]):
                    raise ValueError("Invalid question or task")
                witness(k,shown[0])
                t=call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"]
                u=call.get("connection_phase_seconds",{}).get("submitted")
                if not 0<t<=config["policy"]["service_bound"] or u is not None and not 0<=u<t:
                    raise ValueError("Clock mismatch")
                value=readings.get(k)
                status=(call.get("error") or {}).get("code") or ("complete" if value is not None else "unresolved")
                if status=="complete" and u is None:
                    raise ValueError("No write event")
                counts["retained"]+=1
                yield dict(block=config["id"],field="identity_match" if first else "extinguisher_present",
                           rank=1+len(seen) if first else 0,duration=t,write_s=u,n=1,status=status,
                           outcome=[value["possible"] if first else value["extinguisher_present"]]
                                   if status=="complete" else [],reader=reader(sensor))
            attempted.update(item["view"] for item in q)
        for k,v in readings.items():
            if k not in sites:
                continue
            if k not in seen and v["asset_id"] in identities:
                eligible=False
            seen.add(k)
            identities.add(v["asset_id"])
            if v["asset_id"]==sensor.target:
                hit=k


def history():
    old=[]
    counts=Counter()
    schemas=set()
    sources=[]
    seen=set()
    for n in HISTORY:
        ep=BASE/("row-cross%02d"%n)
        reg=read(ep/"registration.json")
        cfg=reg["config"]
        spec=cfg["transfer"]
        if spec.get("scope")!="one":
            continue
        if spec.get("mode")!="paired":
            counts["excluded_other_tasks"]+=1
            continue
        sensor=TwoViews.public(spec,cfg["instruction"])
        if (not sensor.single_target or cfg["count"]!=4 or cfg["model"]!="gpt-6.1-terra"
                or cfg["effort"]!="medium" or cfg["study"]!="development" or reg["world"] in seen):
            raise ValueError("Different task or duplicate source")
        seen.add(reg["world"])
        schemas.add(reader(sensor))
        sources.append(n)
        for m in ARM:
            old.extend(events(ep/m,cfg,sensor,counts))
    if len(schemas)!=1:
        raise ValueError("Incompatible measurement skills")
    return dict(reader=schemas.pop(),sources=sources,events=old,filter=dict(counts))


def describe(data):
    for k in range(5):
        sample=[r for r in data["events"] if r["rank"]==k]
        valid=[r for r in sample if r["status"]=="complete"]
        pos=[r for r in valid if r["outcome"]==[True]]
        neg=[r for r in valid if r["outcome"]==[False]]
        layouts=lambda s:len(set(x["block"] for x in s))
        yield dict(role="identity" if k else "fixture",rank=k,attempts=len(sample),valid=len(valid),
                   layouts=layouts(valid),positive=len(pos),negative=len(neg),
                   positive_blocks=layouts(pos),negative_blocks=layouts(neg),
                   failed=len(sample)-len(valid),no_write=sum(r["write_s"] is None for r in sample))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--table",type=Path)
    args=parser.parse_args()
    result=history()
    print(result["sources"],result["filter"])
    data=list(describe(result))
    if args.table:
        save_table(args.table,data)
    if args.archive:
        if args.archive.exists():
            if read(args.archive)!=result:
                raise ValueError("Source drift")
        else:
            write(args.archive,result)
    print(*data,sep="\n")
