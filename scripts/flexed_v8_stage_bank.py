"""Freeze earlier, actually submitted observation protocols, never the evaluation answers.

A first multi-view reading, a re-reading of known objects and a mixed
navigation/measurement request are different services. Keep the unsuccessful
ones in their original strata. Do not convert a lost single into an
unobserved response for the remaining views of that row.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.referee import read, lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_history_refresh import root, body_clock
from scripts.flexed_v8_material_protocol import ARM,BASE,TRANSFER_GROUPS,trial,controls
from scripts.flexed_v8_question_shape import PAST,TEMPLATES

HISTORY=PAST+TRANSFER_GROUPS
OUT=BASE/"joint-01"
BANK=OUT/"observed.json"


def instruction(schema):
    return sha256(read_instruction(schema).encode()).hexdigest()


def layout_checks(directory,cfg):
    """No inspection of grade, masks, world contents, or the terminal report."""
    if (cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"
            or cfg["study"]!="development" or cfg["count"]!=4 or set(cfg["order"])!=set(ARM)):
        raise ValueError("Different protocol")
    for m in ARM:
        ep=directory/m
        seals=read(ep/"digests.json")
        if read(ep/"start.json")["registration"]!=digest(directory/"registration.json"):
            raise ValueError("Wrong registration")
        for name in ("private/robot/model_calls.jsonl","private/robot/scheduler.jsonl",
                     "private/flight/flight.jsonl","private/robot/sends.jsonl"):
            if (ep/name).is_file()!=(name in seals) or name in seals and digest(ep/name)!=seals[name]:
                raise ValueError("Changed observation or clock")


def input_scope(data):
    geo=data.get("geometry",{})
    return ("instrument" if set(geo)=={"station","position","yaw"} and not data.get("last_tool_feedback")
            else "controller")


def read_value(key,field,row):
    """Only observed values. Keep exact identities locally just long enough to test agreement."""
    value=row.get("facts",{}).get(field)
    if field=="reading" and isinstance(value,dict) and type(value.get("asset_id")) is str:
        if type(value.get("blocked")) is bool and value.get("possible") is (not value["blocked"]):
            return value["blocked"],(value["asset_id"],value["blocked"])
    if (field=="box_count" and type(value) is int and value>=0 or
            field in ("blocked","cracked") and type(value) is bool):
        return value,value
    return None,None


def sequences(directory,method,match):
    """One decision unit per camera program. No duplicate vote for repeated reading."""
    src=directory/method/"private/robot"
    log=lines(src/"scheduler.jsonl")
    releases={v["call"]:v for v in log if v["event"]=="receipt"}
    stopped={v["step"] for v in log if v["event"]=="pair-handback"
             and v.get("reason")=="missing-or-inconsistent-observations"}
    past=set()
    samples=[]
    for j,job in enumerate(lines(src/"model_calls.jsonl"),1):
        data=job["input"]
        req=data.get("question_photos") or []
        if not req or not all(v["view"].startswith("S") for v in req):
            continue
        keys=[v["view"] for v in req]
        fresh=not past and not data.get("records")
        repeat=bool(past.intersection(keys)) or bool(set(keys).intersection(
               r.get("object_id") for r in data.get("records",[]) if isinstance(r,dict)))
        past.update(keys)
        if job["instructions_sha256"] not in match:
            continue
        if (job["model"]!="gpt-6.1-terra" or job["reasoning_effort"]!="medium" or
                shown_ids(data)!=[v["image_id"] for v in req] or
                len(set(keys))!=len(keys) or len(req)!=len(job["image_sha256"])):
            raise ValueError("Unexpected shapes in the instrument")
        receipt=releases.get(j,{})
        out=(job.get("output") or {}).get("records",[])
        returned={}
        labels={}
        for q,img in zip(req,job["image_sha256"]):
            k=q["view"]
            source=q["image_id"]
            stamp=read(src/(source+".json"))
            if (stamp["key"]!=k or stamp["received"]>job["dispatched_monotonic_seconds"] or
                    stamp["sha256"]!=img or digest(src/(source+".jpg"))!=img):
                raise ValueError("Source identity or time changed")
            rows=[r for r in out if isinstance(r,dict) and r.get("evidence_image_id")==source and
                  r.get("object_id")==k]
            if k in receipt.get("accepted",()) and len(rows)==1:
                v,l=read_value(k,q["field"],rows[0])
                if v is not None:
                    returned[k]=v
                    labels[k]=l
        status=(job.get("error") or {}).get("code")
        if not status:
            status=("handoff" if j in stopped else "complete" if len(returned)==len(req)
                    and not receipt.get("conflict") and not receipt.get("violations") else "unresolved")
        start=job["dispatched_monotonic_seconds"]
        t=job["return_monotonic_seconds"]-start
        setup=job.get("connection_phase_seconds",{}).get("submitted")
        if not (0<t<=48 and (setup is None or 0<=setup<t)):
            raise ValueError("Historical time range")
        samples.append(dict(duration=t,write_s=setup,status=status,views=keys,field=match[job["instructions_sha256"]],
                            scope=input_scope(data),stage="repeat" if repeat else "initial" if fresh else "later",
                            value=returned,labels=labels))
    return samples


def assemble(records,block):
    """Do not use hidden outcomes, future roles or method names in the frozen bank."""
    collects=[]
    full=[]
    for row in records:
        if not row:
            continue
        first=row[0]
        if first["stage"]!="initial":
            continue
        if len(first["views"])==4:
            full.append(first)
        elif len(first["views"])==1:
            single=[]
            for part in row:
                if (part["stage"]=="repeat" or len(part["views"])!=1 or part["field"]!=first["field"]):
                    break
                single.append(part)
                if len(single)==4 or part["status"]!="complete":
                    break
            collects.append(single)
    if not full and not collects:
        return None
    labels=defaultdict(set)
    for sample in full+[v for a in collects for v in a]:
        for k,v in sample["labels"].items():
            labels[k].add(v)
    names={i["field"] for i in full+[s[0] for s in collects]}
    if len(names)!=1:
        raise ValueError("Unexpected schema change within a site")
    def export(seq):
        keys=[k for v in seq for k in v["views"]]
        outcome=[v["value"].get(k) for v in seq for k in v["views"]]
        error=next((v["status"] for v in seq if v["status"]!="complete"),None)
        if len(set(keys))!=len(keys):
            raise ValueError("Repeated view in first pass")
        status=error or ("complete" if len(keys)==4 and None not in outcome else "partial")
        return dict(scope=seq[0]["scope"],duration=[v["duration"] for v in seq],
                    write_s=[v["write_s"] for v in seq],status=status,values=outcome if status=="complete" else [],
                    observations=[dict(scope=v["scope"],status=v["status"],
                        outcome=[v["value"][k] for k in v["views"]] if v["status"]=="complete" else [])
                        for v in seq])
    return dict(block=block,field=names.pop(),disagreement=any(len(v)>1 for v in labels.values()),
                each=[export(s) for s in collects],together=[export([v]) for v in full])


def build(history=HISTORY):
    from research.flexed_v8.mobile import distance
    if not history or tuple(history)!=HISTORY[:len(history)]:
        raise ValueError("Use a complete historical prefix")
    match={}
    for task,n in TEMPLATES:
        spec=controls(trial(n))["inspection"]
        if getattr(spec,"single_target",False):
            continue
        match[instruction(spec)]=spec.name("S1")
    output=[]
    audit=[]
    moves=[]
    for i,n in enumerate(history):
        directory=root(n)
        cfg=read(directory/"registration.json")["config"]
        layout_checks(directory,cfg)
        block="past-%03d"%i
        records=[]
        for m in ARM:
            group=sequences(directory,m,match)
            records.append(group)
            for v in group:
                audit.append(dict(field=v["field"],scope=v["scope"],stage=v["stage"],count=len(v["views"]),
                                  status=v["status"],duration=v["duration"],write_s=v["write_s"],block=block))
            g,spans=body_clock(directory/m)
            for a,b,t in spans:
                if a!=b:
                    moves.append(dict(block=block,roles=a[0]+b[0],meters=distance(g[a],g[b]),seconds=t))
        row=assemble(records,block)
        if row:
            output.append(row)
    return dict(series=output,legs=moves),audit


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["field"],r["scope"],r["stage"],r["count"]].append(r)
    for key,items in sorted(groups.items()):
        with_clock=[v["duration"]-v["write_s"] for v in items
                    if v["write_s"] is not None and v["status"]=="complete"]
        yield dict(field=key[0],scope=key[1],stage=key[2],width=key[3],
                   layouts=len({i["block"] for i in items}),calls=len(items),
                   complete=sum(v["status"]=="complete" for v in items),
                   timeout=sum(v["status"]=="timeout" for v in items),
                   unresolved=sum(v["status"]=="unresolved" for v in items),
                   handoff=sum(v["status"]=="handoff" for v in items),
                   with_written_clock=len(with_clock),
                   median_written_s=round(median(with_clock),5) if with_clock else "",
                   median_s=round(median(i["duration"] for i in items),5))


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("--freeze",action="store_true")
    arg.add_argument("--table",type=Path)
    args=arg.parse_args()
    data,audit=build()
    print(len(data["series"]),len(data["legs"]),len(audit))
    if args.freeze:
        OUT.mkdir(parents=True,exist_ok=True)
        if not BANK.exists():
            write(BANK,data)
        if read(BANK)!=data:
            raise ValueError("History changed after freeze")
        print("bank",digest(BANK))
    summary=list(aggregate(audit))
    for r in summary:
        print(*r.values())
    if args.table:
        save_table(args.table,summary)
