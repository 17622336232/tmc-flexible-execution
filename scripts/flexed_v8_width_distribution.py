"""Reweight *controlled* schedules by fully observed prior front releases.

The estimator never receives these weights or answers. Counts use only
live admitted claims corroborated by their actual attachments. An unknown
is not a negative. Do not pool the readings of incomplete programs.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_width_control import ARMS,PHASES,summary,masks
from scripts.flexed_v8_field_protocol import GROUPS,SOURCES,BASE,ARM,study
from scripts.flexed_v8_field_report import NAMES
from scripts.flexed_v8_joint_protocol import PREVIOUS,trial
from scripts.flexed_v8_stage_bank import layout_checks
from scripts.flexed_v8_row import public_controls
from scripts.flexed_v8_cohort_report import save_table

SITES=("S1","S2","S3","S4")


def shape(cfg):
    t=cfg["transfer"]
    c=t.get("condition",{})
    return t["family"],t.get("scope"),c.get("op"),c.get("value")


def retrieve(sensor,root):
    log=lines(root/"scheduler.jsonl")
    receipts={v["call"]:v for v in log if v["event"]=="receipt"}
    if len(receipts)!=sum(v["event"]=="receipt" for v in log):
        raise ValueError("Ambiguous receipt")
    seen={}
    pair=getattr(sensor,"pair_sources",False)
    targeted=getattr(sensor,"single_target",False)
    for i,r in enumerate(lines(root/"model_calls.jsonl"),1):
        reply=r.get("output") or {}
        ack=receipts.get(i)
        if not ack:
            continue
        if ack["violations"] or ack["conflict"]:
            return None,"conflict"
        ids=shown_ids(r["input"])
        for k in set(ack["accepted"])&set(SITES):
            rows=[]
            for v in reply.get("records",()) or ():
                if not isinstance(v,dict) or v.get("object_id")!=k:
                    continue
                item=sensor.fields(v,SITES)
                if not item or item[0][0]!=k:
                    continue
                pic=v.get("evidence_image_id")
                if (not isinstance(pic,str) or not pic.startswith("onboard_") or not pic[8:].isalnum()
                        or ids.count(pic)!=1 or pic not in ack["source_ids"]):
                    raise ValueError("Claim outside issued evidence")
                meta=read(root/(pic+".json"))
                if (meta["key"]!=k or meta["received"]>r["dispatched_monotonic_seconds"]
                        or not r["return_monotonic_seconds"]<=ack["t"]
                        or not meta["sha256"]==r["image_sha256"][ids.index(pic)]==digest(root/(pic+".jpg"))):
                    raise ValueError("Mismatched or premature evidence")
                value=item[0][1]
                if pair:
                    release=(value["asset_id"]==sensor.target if targeted else not value["blocked"])
                    if release is not value["possible"]:
                        return None,"inconsistent-predicate"
                    value=release
                rows.append(value)
            if len(rows)!=1:
                return None,"unbound-reading"
            if k in seen and seen[k]!=rows[0]:
                return None,"inconsistent-reading"
            seen[k]=rows[0]
    if targeted:
        hits={k for k,v in seen.items() if v}
        if len(hits)!=1:
            return None,"not-located"
        # This contract identifies one unique target. Do not supply any
        # unobserved quantities or attributes of other locations.
        return "".join(str(int(k in hits)) for k in SITES),"unique-target"
    if set(seen)!=set(SITES):
        return None,"incomplete-survey"
    hits={k for k,v in seen.items() if v} if pair else sensor.released(SITES,seen)
    return "".join(str(int(k in hits)) for k in SITES),"complete-survey"


def observations():
    names={shape(study(n)):n for n in GROUPS}
    if len(names)!=len(GROUPS):
        raise ValueError("Unclassified relative release")
    for n in PREVIOUS+SOURCES+GROUPS:
        cfg=study(n) if n in GROUPS else trial(n)
        key=names[shape(cfg)]
        home=BASE/cfg["id"]
        layout_checks(home,cfg)
        sensor=public_controls(cfg)["inspection"]
        rows=[retrieve(sensor,home/m/"private/robot") for m in ARM]
        good=[w for w,tag in rows if w is not None]
        # Historical weighting uses only one complete, internally
        # consistent mask per layout, never a vote per successful arm.
        mask=good[0] if good and len(set(good))==1 else None
        yield n,key,mask,rows


def public(rows):
    for n,k,mask,obs in rows:
        reason="disagreement" if not mask and any(q for q,_ in obs) else ("no-covered-program" if not mask else "")
        yield dict(group=n,task=NAMES[k],primary_support=sum(q is not None for q,_ in obs),
                   unobserved_programs=sum(q is None for q,_ in obs),unsupported=reason,
                   required_other_views=mask.count("1") if mask else "",
                   planning_turns_ineligible=sum(t=="unbound-reading" for _,t in obs))


def weight(rows,ids):
    parts=defaultdict(list)
    seen=set()
    for n,key,mask,_ in rows:
        if n not in ids:
            continue
        if n in seen:
            raise ValueError("Duplicate layout weight")
        seen.add(n)
        if mask is not None:
            if not isinstance(mask,str) or len(mask)!=4 or set(mask)-{"0","1"}:
                raise ValueError("Masked or malformed condition")
            parts[key].append(mask)
    if seen!=set(ids) or set(parts)!=set(GROUPS):
        raise ValueError("Missing scenario family")
    return parts


def scenarios(arms,book,weights,name,scope="all"):
    groups=GROUPS if scope=="all" else (scope,)
    for arm in arms:
        nested=[]
        for n in groups:
            events=[]
            for m in weights[n]:
                for p in PHASES:
                    v=book[n,m,p,arm]
                    if not v["complete"]:
                        raise ValueError("Do not impute a new plan")
                    events.append(v)
            nested.append(events)
        avg=lambda f:round(mean(mean(f(v) for v in vs) for vs in nested),6)
        yield dict(source=name,task=NAMES.get(scope,scope),arm=arm,
              tasks=len(groups),layouts=sum(len(weights[n]) for n in groups),
              many_probability=avg(lambda x:x["mask"].count("1")>=2),
              seconds=avg(lambda x:x["elapsed"]),with_cost_s=avg(lambda x:x["elapsed"]+.001*x.get("cpu_ms",0.)),
              wait_s=avg(lambda x:x["wait"]),calls=avg(lambda x:x["calls"]),
              ideal_s=avg(lambda x:x["best_first_s"]+.001*x.get("cpu_ms",0.)))


def reweight(measures,rows):
    list(summary(measures)) # exact cross product
    book={(v["group"],v["mask"],v["phase"],v["arm"]):v for v in measures}
    full={n:["".join(str(int(x)) for x in b) for b in masks(s)] for n,s in zip(GROUPS,SOURCES)}
    for label,weights in (("uniform",full),("prior",weight(rows,PREVIOUS)),
                          ("joint-01",weight(rows,SOURCES)),("field-02",weight(rows,GROUPS))):
        for scope in ("all",*GROUPS):
            yield from scenarios(ARMS,book,weights,label,scope)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("controls",type=Path)
    p.add_argument("--table",type=Path)
    p.add_argument("--counts",type=Path)
    a=p.parse_args()
    cases=list(observations())
    data=list(reweight(lines(a.controls),cases))
    if a.counts:
        save_table(a.counts,list(public(cases)))
    if a.table:
        save_table(a.table,data)
    print("layouts",Counter((k,mask.count("1") if mask else "unknown") for n,k,mask,_ in cases if n in PREVIOUS))
    for r in data:
        if r["task"]=="all":
            print(r["source"],r["arm"],round(r["many_probability"],3),round(r["with_cost_s"],3))
