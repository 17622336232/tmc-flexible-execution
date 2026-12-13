"""Mechanism audit for the fixed completed routes; never estimates natural success.

Reprices recorded service intervals on a frozen event order, preserving actual
intra-call physical work. If a synthetic service finishes first the observed
physical packet is still charged. This sensitivity calculation never chooses
an earlier action, makes a request, or changes an acceptance decision.
"""
from pathlib import Path
from collections import defaultdict
import argparse
from statistics import mean,median
from research.flexed_v8.referee import read,lines
from research.flexed_v8.schedule import union,metrics
from research.flexed_v8.history import stats,digest
from scripts.flexed_v8_diagnostics import write


def fixed_order(folder,seconds):
    run=read(folder/"result.json")
    robot=folder/"private/robot"
    if "started" not in run:
        return None
    calls=lines(robot/"model_calls.jsonl")
    physical=lines(robot/"physical.jsonl")
    if any("return_monotonic_seconds" not in v for v in calls):
        return None
    # A component is a contiguous union including at least one service.
    # Replace its service duration. Keep the offsets of recorded physical
    # actions already started during that service. No time saving on work
    # that continues after the synthetic answer.
    spans=[(r["dispatched_monotonic_seconds"],r["return_monotonic_seconds"]) for r in calls]
    actions=[(r["start"],r["end"]) for r in physical]
    if any(a[1]>b[0] for a,b in zip(spans,spans[1:])):
        raise ValueError("Unexpected parallel service slots")
    delta=0.
    for (a,b) in spans:
        concurrent=[e for t,e in actions if a<=t<b]
        physical_end=max(concurrent,default=a)
        if any(t<a<e for t,e in actions):
            raise ValueError("Request dispatched during a physical action, use event replay")
        before=max(physical_end,b)-a
        after=max(physical_end,a+seconds)-a
        delta+=after-before
    return run["elapsed"]+delta


def details(ep,grid):
    robot=ep/"private/robot"
    stamp=read(ep/"grade.json")
    calls=lines(robot/"model_calls.jsonl")
    plan=lines(robot/"flex.jsonl")
    ref=lines(robot/"baseline.jsonl")
    route=lines(robot/"physical.jsonl")
    before=0.
    behind=0.
    for event in route:
        if not event["ok"]:
            continue
        during=[r for r in calls if r.get("dispatched_monotonic_seconds",float("inf"))<=event["start"]
                <r.get("return_monotonic_seconds",0)]
        if during:
            before+=1
            behind+=int(event["end"]>during[0]["return_monotonic_seconds"])
    decisions=[r for r in plan if r["event"]=="decision"]
    summary=next((r for r in reversed(plan) if r["event"]=="summary"),{})
    coverage=[
        dict(at=i+1,inputs=len(v["image_sha256"]),read=v["input"].get("read_now"),
             service=round(v["wall_seconds"],5),
             outputs=sorted({q.get("object_id","") for q in ((v.get("output") or {}).get("records") or [])
                              if isinstance(q,dict)}),
             action=((v.get("output") or {}).get("action") or {}).get("type"))
        for i,v in enumerate(calls)]
    return dict(grade=stamp,readings=coverage,started_in_flight=before,completed_in_flight=before-behind,
                summary=summary,selection=[dict(mode=r["selected"],why=r["why"],state=r["state"],
                    actual_open=r["obligations"],offered=r["offered"],prices=r.get("prices"),
                    scores=r["scores"]) for r in decisions],
                action_costs=[dict(kind=r["kind"],ok=r["ok"],duration=r["end"]-r["start"]) for r in route],
                stream_statements=sum(e["event"]=="stream-dispatch" for e in ref),
                hierarchy_edits=sum(e["event"]=="hierarchical-reflection" for e in ref),
                fixed_order_s={str(duration):fixed_order(ep,duration) for duration in grid} if stamp["strict"] else {},
                grades_sha256=digest(ep/"grade.json"),sends_sha256=digest(robot/"sends.jsonl") if (robot/"sends.jsonl").exists() else None)


def compare(root,grid=(3.,6.,12.,30.)):
    reg=read(root/"registration.json")
    result={}
    for name,method in reg["arm_order"]:
        ep=root/name/method
        result.setdefault(name,{})[method]=details(ep,grid) if (ep/"grade.json").is_file() else None
    pairs={}
    for name,row in result.items():
        if not row.get("original") or not row.get("flexed"):
            continue
        base=row["original"]
        a=base["grade"]
        pairs[name]={}
        for method,data in row.items():
            if data is None:
                continue
            b=data["grade"]
            good=a["strict"] and b["strict"]
            pairs[name][method]=dict(delta_success=int(b["strict"])-int(a["strict"]),
                paired_capped_s=a["capped_s"]-b["capped_s"],
                paired_observed_s=a["elapsed_s"]-b["elapsed_s"] if good else None,
                call_saving=a["calls"]-b["calls"],service_saving_s=a["service_s"]-b["service_s"],
                overlap_gain_s=b["overlap_s"]-a["overlap_s"],
                at_same_service_s={k:base["fixed_order_s"][k]-v for k,v in data["fixed_order_s"].items()}
                    if good else {})
    return dict(role="Development only. Repricing conditional on executed paths and outcomes. No causal effect estimate.",
                registration=digest(root/"registration.json"),full=result,contrasts=pairs)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("block",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    report=compare(args.block)
    write(args.out,report)
    for name,row in report["contrasts"].items():
        for method,metrics in row.items():
            print(name,method,metrics)
