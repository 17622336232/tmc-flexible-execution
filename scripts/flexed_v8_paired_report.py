"""Small, preregistered, two-view development cohort. No live transport.

The public table contains numeric durations, approved action/plan categories,
and anonymous pose names. Rebuilding it requires the private sealed trials.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
from math import isfinite
from xml.etree import ElementTree

from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_generalization import ARM,PAIRED,config,code_id
from scripts.flexed_v8_cohort_report import aggregate,save_table,request_work
from scripts.flexed_v8_mobile_analysis import audit,BASE,safe_table,clock_data,overlap_at,check_csv

PUBLIC=Path("docs/FLEXED_V8_PAIRED_METRICS.csv")
SNAPSHOT="aae8fcde8e163c35c76a63bc5b53aac6fa4cbaffd7db138dddf94f8e8144a84f"


def literal_plan(first,method):
    """Literal opening movement, first camera batch and condition in the
    first answer. Do not equate a syntactic guard with successful execution."""
    initial=""
    batch=0
    conditional=False
    if method=="srdrone":
        tree=first.get("xml")
        if isinstance(tree,str) and "<!" not in tree and len(tree)<65536:
            try:
                nodes=list(ElementTree.fromstring(tree).iter())
            except ElementTree.ParseError:
                nodes=[]
            initial=next((n.get("name","") for n in nodes if n.tag in ("Goto","Visit","Inspect")),"")
            port=next((n.get("name","") for n in nodes if n.tag in ("Probe","Inspect")),"")
            batch=len(port.split("|")) if port else 0
            conditional=any(n.tag=="Visible" for n in nodes)
    if method=="typefly":
        text=first.get("program")
        if isinstance(text,str):
            moves=re.findall(r"[ivg]\(\s*['\"]([SD][1-4])['\"]\s*\)",text)
            initial=moves[0] if moves else ""
            ports=re.findall(r"[ip]\(\s*['\"]([SD1-4| ]+)['\"]\s*\)",text)
            batch=len(ports[0].split("|")) if ports else 0
            conditional="?" in text
    if method=="flexed":
        work=first.get("work")
        if isinstance(work,dict):
            order=work.get("sweep")
            if isinstance(order,list) and order:
                initial=order[0]
            batch=4 if work.get("on_read")=="together" else int(work.get("on_read")=="each")
    if not isinstance(initial,str) or not re.fullmatch("[SD][1-4]",initial):
        initial=""
    return dict(planned_start=initial,planned_batch=batch,explicit_program_guard=conditional)


def detail(n,method):
    cfg=config(n)
    folder=BASE/cfg["id"]/method
    row=audit(folder,cfg)
    grade=read(folder/"grade.json")
    events=lines(folder/"private/robot/scheduler.jsonl")
    calls=lines(folder/"private/robot/model_calls.jsonl")
    jobs,body,_=clock_data(folder)
    if len(calls)!=len(jobs) or len(calls)!=row["dispatched"] or any(
            r["model"]!=cfg["model"] or r["reasoning_effort"]!=cfg["effort"] for r in calls):
        raise ValueError("Changed request conditions")
    first=(calls[0].get("output") or {}) if calls else {}
    delegated=next((e for e in events if e["event"]=="pair-delegation"),{})
    choices=[e for e in events if e["event"]=="selection" and "age_s" in e]
    ahead=[e for e in events if e["event"]=="advance"]
    for move in ahead:
        if not any(c["step"]==move["step"] and c.get("target")==move["site"]
                   and c["selected"]==move["selected"] and c["proof"]["ok"]
                   and c["blocks"]>=cfg["policy"]["min_rows"] for c in choices):
            raise ValueError("Unproved change")
        start,end,_,_=jobs[move["step"]-1]
        if not start<=move["t"]<end:
            raise ValueError("Late dispatch")
    waits=[j[1]-j[0]-overlap_at([j],body,method) for j in jobs]
    widths=[len(r["input"].get("question_photos",[])) for r in calls]
    read_wait=sum(s for s,w in zip(waits,widths) if w)
    entry=sum(waits[:1])
    rest=sum(waits[1:])
    if abs(entry+rest-row["wait_s"])>.001:
        raise ValueError("Request partition")
    adoption=grade["evidence"]
    full=[i for i,x in enumerate(widths,1) if x==4]
    used=any(sum(k["call"]==i for k in adoption.values())==4 for i in full)
    prepared=[c["preparation_seconds"] for c in calls]
    extra=request_work(folder)
    start=next((k for k in row["route"].split() if re.fullmatch("[SD][1-4]",k)),"")
    actions=[k for k in row["route"].split() if re.fullmatch("[SD][1-4]",k)]
    return dict(next(safe_table([row])),task_scope=cfg["transfer"]["scope"],opening=start,
                **literal_plan(first,method),entry_wait_s=round(entry,6),later_wait_s=round(rest,6),
                read_wait_s=round(read_wait,6),control_after_entry_s=round(rest-read_wait,6),
                setup_s=round(sum(sum(p.values()) for p in prepared),6),
                session_ready_s=round(sum(p["credentials"] for p in prepared),6),
                distinct_visited=len(set(actions)),repeat_visits=len(actions)-len(set(actions)),
                probe_count=sum(w>0 for w in widths),batch_count=sum(w>1 for w in widths),
                first_batch=next((w for w in widths if w),0),max_batch=max(widths,default=0),
                whole_request="whole_read" if full else "no_whole",whole_adopted=used,
                audit_rows=grade["audit_rows"],secondary_rows=grade["secondary_rows"],
                essential=len(grade["indispensable"]),delegated=bool(delegated.get("accepted")),
                handed_back=sum(e["event"]=="pair-handback" for e in events),
                scheduled_reads=sum(e["event"]=="pair-follow" for e in events),
                supported=sum(bool(c.get("scores")) for c in choices),
                unsupported=sum(c["why"] in ("no-history-support","no-matching-field") for c in choices),
                selection="changed" if ahead else ("kept" if any(c.get("scores") for c in choices) else "not_compared"),
                exposure_restorations=sum(e["event"]=="restore-after-advance" for e in events),
                timeouts=sum((c.get("error") or {}).get("code")=="timeout" for c in calls),
                **{k:extra[k] for k in ("image_attachments","repeated_images","already_in_record",
                                       "probe_all_recorded","report_duplicate_rows")})


def cohort():
    regs=[read(BASE/config(n)["id"]/"registration.json") for n in PAIRED]
    if (code_id(regs)!=SNAPSHOT or len({r["world"] for r in regs})!=len(regs)
            or any(r["config"]!=config(n) for r,n in zip(regs,PAIRED))):
        raise ValueError("Mixed or changed study")
    return [detail(n,m) for n in PAIRED for m in config(n)["order"]]


def verify(rows):
    if [(r["group"],r["method"]) for r in rows]!=[(config(n)["id"],m) for n in PAIRED for m in config(n)["order"]]:
        raise ValueError("Missing, repeated or reordered development block")
    for r in rows:
        def count(k):
            val=int(r[k])
            if val<0:
                raise ValueError("Negative count")
            return val
        n=int(r["group"][-2:])
        cfg=config(n)
        if (count("dispatched")>cfg["per_arm"] or count("audit_rows")!=count("secondary_rows")+count("delivered")
                or not count("adopted")<=count("essential")<=count("delivered")<=count("required")
                or count("batch_count")>count("probe_count") or count("probe_count")>count("dispatched")
                or count("max_batch")>4 or count("first_batch")>count("max_batch")
                or count("early")>count("supported") or count("exposure_restorations")>count("early")
                or r["method"]!="flexed" and (count("scheduled_reads") or r["delegated"]=="True" or count("early"))
                or n!=33 and (count("supported") or count("early"))
                or (r["selection"]=="changed")!=bool(count("early"))
                or r["task_scope"]!=cfg["transfer"]["scope"]
                or (r["task_scope"]=="one" and count("required")!=2)):
            raise ValueError("Invalid evidence or schedule accounting")
        for key in ("entry_wait_s","later_wait_s","read_wait_s","control_after_entry_s","wait_s"):
            if not isfinite(float(r[key])) or float(r[key])<-.000001:
                raise ValueError("Invalid cost")
        if (abs(float(r["entry_wait_s"])+float(r["later_wait_s"])-float(r["wait_s"]))>1.e-4
                or abs(float(r["read_wait_s"])+float(r["control_after_entry_s"])-float(r["later_wait_s"]))>1.e-4):
            raise ValueError("Broken waiting split")
    return aggregate(rows)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--table",type=Path,default=PUBLIC)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--audit",action="store_true")
    opt=ap.parse_args()
    if opt.write:
        save_table(opt.table,cohort())
    records=check_csv(opt.table)
    stats=verify(records)
    if opt.audit:
        sealed=[{k:str(v) for k,v in r.items()} for r in cohort()]
        if records!=sealed:
            raise ValueError("Different private capture")
    print(json.dumps(stats,indent=2))
