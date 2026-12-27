"""Non-destructive projection of earlier service outcomes under a shared receiver.

No archived grade, mask or terminal truth is used to price a policy. An
explicit sensitivity is separate from both executable histories. A fresh
input without the required source, call scope or clock is never filled.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from research.flexed_v8.mobile import Ledger
from research.flexed_v8.remaining_notice import witness
from research.flexed_v8.task_constraints import scoped_measurements
from scripts.flexed_v8_live_slots import GROUPS,study,sources,mission,controls,snapshots
from scripts.flexed_v8_stage_bank import (sequences,assemble,read_value,HISTORY,ARM,
                                       trial,controls as original,layout_checks,instruction)
from scripts.flexed_v8_choice_history import records,SOURCES,STAGES
from scripts.flexed_v8_mixed_history import ROOT,robot,read,lines,digest
from scripts.flexed_v8_mixed_results import filled,save
from scripts.flexed_v8_bundle_results import SEALED

LOCK="c1fd70e63deb21a86641054c6f4b4a6a540080c25d0b8922c2f73c284b52347a"
VERSIONS=("archived","prior-code","checked","optimistic-only")
FULL=tuple(HISTORY)+SOURCES+GROUPS


def review(base,c,schema,job,sample):
    qs=job["input"]["question_photos"]
    shown={q["image_id"]:read(robot(base,q["image_id"]+".json")) for q in qs}
    if (len(shown)!=4 or c["instruction"]!=job["input"]["authorized_task"]
            or job.get("error") or job["input"].get("records")
            or instruction(schema)!=job["instructions_sha256"]
            or [q["view"] for q in qs]!=sample["views"]
            or any(shown[q["image_id"]]["sha256"]!=h for q,h in zip(qs,job["image_sha256"]))
            or abs(sample["duration"]-(job["return_monotonic_seconds"]-
                                       job["dispatched_monotonic_seconds"]))>1.e-6):
        raise ValueError("Different earlier request")
    epoch,={q["epoch"] for q in shown.values()}
    book=Ledger(tuple(sample["views"]),epoch,schema=schema)
    x=job["output"]
    pre=scoped_measurements(x,qs,book,shown)
    now=job["return_monotonic_seconds"]
    verdict=witness(x,qs,book,shown,now)
    if book.rows or book.released or book.violations or book.conflict:
        raise ValueError("A shadow examination changed the live receiver")
    # Raw values are tested only as an optimistic sensitivity here.
    # A real status cannot be created from the label we hope to find.
    only={"records":x["records"]}
    test=deepcopy(book)
    known=test.accept(only,shown,now)
    left=sorted(v.name for v in test.outstanding)
    model=dict(only,pending=left+["H"])
    if (set(known)!=set(book.sites) or test.violations or test.conflict
            or not witness(model,qs,book,shown,now)):
        raise ValueError("The structured positive control failed")
    for bad in ([book.sites[0]]+left,["H"] if left else ["D1","H"],left+["H","H"]):
        if witness(dict(only,pending=bad),qs,book,shown,now):
            raise ValueError("The witness released a false claim")
    if witness(dict(model,uncertain=True),qs,book,shown,now):
        raise ValueError("Admitted an uncertain observation")
    values={}
    labels={}
    for row in x["records"]:
        k=row["object_id"]
        values[k],labels[k]=read_value(k,schema.name(k),row)
    if values!=test.measurements:
        raise ValueError("Unsupported measurement")
    tail=qs[-1]["image_id"]
    role=("current" if job["input"].get("current_image_id")==tail else "stored")
    prior=pre is not x and pre==only
    verified=prior or verdict is not None
    out=dict(previous=prior,checked=verified,layer=verdict.origin if verdict else "prior" if prior else "unverified",
             structured_control=True,remaining=len(left),negative_controls=4,attachment=role)
    return out,dict(sample,value=values,labels=labels,status="complete")


def replacements(bank):
    updates={v:{} for v in VERSIONS}
    cases=[]
    for before in bank["series"]:
        if not any(x["status"]!="complete" and all(z["scope"]=="instrument" for z in x["observations"])
                   for x in before["together"]):
            continue
        block=before["block"]
        n=FULL[int(block.split("-")[-1])]
        path=ROOT/("row-cross%02d"%n)
        if n in HISTORY:
            cfg=trial(n)
            schema=original(cfg)["inspection"]
            layout_checks(path,cfg)
        else:
            _,cfg,schema=records(n)
        raw=[sequences(path,k,{instruction(schema):schema.name("S1")}) for k in ARM]
        if assemble(raw,block)!=before:
            raise ValueError("Cannot reconstruct earlier bank")
        variants={k:deepcopy(raw) for k in VERSIONS}
        for j,arm in enumerate(ARM):
            if not raw[j]:
                continue
            item=raw[j][0]
            if len(item["views"])!=4 or item["status"]=="complete" or item["scope"]!="instrument":
                continue
            base=path/arm
            job,=[v for v in lines(robot(base,"model_calls.jsonl"))
                  if len(v["input"].get("question_photos",()))==4 and
                  abs(v["return_monotonic_seconds"]-v["dispatched_monotonic_seconds"]-item["duration"])<1.e-6]
            diag,changed=review(base,cfg,schema,job,item)
            cases.append(dict(task=n,arm=arm,before=item["status"],**diag))
            for label,take in (("prior-code",diag["previous"]),("checked",diag["checked"]),
                               ("optimistic-only",True)):
                if take:
                    variants[label][j][0]=changed
        for label in VERSIONS:
            revised=assemble(variants[label],block)
            if revised["disagreement"] or revised["each"]!=before["each"]:
                raise ValueError("Do not rewrite an incomplete control")
            if label!="optimistic-only" and any(v["task"]==n and v["attachment"]=="stored"
                    and v["checked"] for v in cases):
                raise ValueError("A stored-only service cannot price a live read")
            updates[label][block]=revised
    return updates,cases


def changes(bank,tables,label):
    return dict(bank,series=[tables[label].get(row["block"],row) for row in bank["series"]])


class FirstRead(Exception):
    pass


def price(n,bank,clocks,*,flags=None,inspect=None):
    cfg,h,offer,c=sources(n,bank,clocks)
    seen={}
    from research.flexed_v8 import paired_choice
    from unittest.mock import patch
    normal=paired_choice.first_batch
    def decide(*args,**kw):
        q=normal(*args,**kw)
        if q.get("why")=="calculation-limit":
            raise ValueError("Budget clipped before any observation")
        if inspect:
            inspect(q,args)
        seen.update(q)
        raise FirstRead
    def setup(stack,robot):
        stack.enter_context(patch.object(paired_choice,"first_batch",decide))
    try:
        # Execution stops before looking at the first simulated answer.
        mission(cfg,h,offer,c,"0001","ordinary",flags=dict(verify_remaining=True,**(flags or {})),
                setup_control=setup)
    except FirstRead:
        pass
    if not seen:
        raise ValueError("No registered offer")
    return dict(width=4 if seen.get("changed") and seen["selected"]=="together" else 1,
           estimated_gain=seen.get("scores",{}).get("together",{}).get("gain_s"),
           paired=seen.get("blocks"),why=seen["why"],unverified=seen.get("unresolved_group"),
           checks=all(seen.get(k,{}).get("ok") for k in ("proof","reference","stream")))


def priced(stages,revised):
    cache=filled()
    unique={}
    for stage,bank in stages:
        for label in VERSIONS:
            snapshot=changes(bank,revised,label)
            for n in GROUPS:
                schema=controls(study(n))["inspection"]
                k=n,repr([q for q in snapshot["series"] if q["field"]==schema.name("S1")])
                if k not in unique:
                    unique[k]=price(n,snapshot,cache[1])
                v=unique[k]
                if v["width"]==4 and not v["checks"]:
                    raise ValueError("Missing causal certificate")
                yield dict(task=n,stage=stage,receiver=label,
                           forward=stage!="before-new",**v)


def history():
    if digest(Path("docs/FLEXED_V8_NOTICE_PROTOCOL.md"))!=LOCK:
        raise ValueError("Revised development criteria")
    stages=list(snapshots())
    tables,cases=replacements(stages[-1][1])
    if len(cases)!=5:
        raise ValueError("New initial measurement found")
    return stages,tables,cases


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    stages,updates,cases=history()
    rows=list(priced(stages,updates))
    save(args.prefix,"RECEIPTS",cases)
    save(args.prefix,"CHOICES",rows)
    for t in STAGES:
        print(t,{k:[v["task"] for v in rows if v["stage"]==t and v["receiver"]==k
               and v["width"]==4] for k in VERSIONS})
