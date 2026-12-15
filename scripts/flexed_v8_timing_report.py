"""Separate the authored plan, accepted intervention and actual evidence.

Reconstruct a complete matched cohort, never a preferred successful subset.
Public results can be verified without images or access to model services.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean
from collections import Counter
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_generalization import ARM,config,code_id
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,check_csv
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_execution_roles import measure,breakdown,COSTS
from scripts.flexed_v8_paired_report import literal_plan
from scripts.flexed_v8_timing_protocol import PROSPECTIVE

PUBLIC=Path("docs/FLEXED_V8_TIMING_METRICS.csv")
SNAPSHOT="8cb309ca96fea48e891e32a11c2c62dfc443eaa71f7ff11b630025c519f2aac5"


def released_capacity(cfg,calls,jobs,body):
    """Same-route sensitivity for two consecutive required close-ups.

    Retrospective upper bound for that recorded route only. The identity
    of the *actual* next request indexes the clock measurement here. This
    is never an online rule. Both sites must already be required before
    the first send. A stopover, duplicate, stale or optional view gets
    no credit. One in-flight service, no change to response times.
    """
    from research.flexed_v8.inspection import Inspection
    spec=cfg["transfer"]
    if spec.get("mode") or not spec.get("condition"):
        return 0.,0
    schema=Inspection.load(spec)
    sites=tuple("S%d"%(i+1) for i in range(cfg["count"]))
    total=0.
    events=0
    for i,(left,right) in enumerate(zip(calls,calls[1:])):
        here=left["input"]
        there=right["input"]
        asked=here.get("question_photos",[])
        nxt=there.get("question_photos",[])
        if (len(asked)!=1 or len(nxt)!=1 or left.get("error") or right.get("error")
                or here["scene_conditions"]["state_version"]!=there["scene_conditions"]["state_version"]
                or here["scene_conditions"]["dynamic"] is not False):
            continue
        a,b=asked[0]["view"],nxt[0]["view"]
        if not (a!=b and a.startswith("D") and b.startswith("D")
                and (a,b)==(here["geometry"]["station"],there["geometry"]["station"])):
            continue
        seen=[item for row in here["records"] for item in schema.fields(row,sites)]
        known=dict(seen)
        if (len(known)!=len(seen) or not set(sites)<=set(known) or a in known or b in known):
            continue
        ready=schema.released(sites,known)
        if not {"S"+a[1:],"S"+b[1:]}<=ready:
            continue
        start,end,*_=jobs[i]
        actions=[r for r in body if start<=r[0] and r[1]<=jobs[i+1][0]]
        if [x[2:] for x in actions]!=[("move",b),("photo",b)]:
            continue
        total+=min(end-start,sum(y-x for x,y,*_ in actions))
        events+=1
    return total,events


def detail(n,m):
    cfg=config(n)
    f=BASE/cfg["id"]/m
    base=measure(n,m,"timing")
    grade=read(f/"grade.json")
    evidence=grade["evidence"]
    p=f/"private/robot"
    decisions=lines(p/"scheduler.jsonl")
    calls=lines(p/"model_calls.jsonl")
    begin=calls[0].get("output") or {}
    work=begin.get("work") or {}
    first=literal_plan(begin,m)
    groups=[v for v in decisions if v.get("stage")=="grouping"]
    quotes=[v for v in decisions if v["event"]=="selection" and "age_s" in v]
    by_step={r["step"]:r for r in quotes}
    launches=[v for v in decisions if v["event"]=="advance"]
    used={r["step"]:r for r in grade["adopted"]}
    jobs,body,_=clock_data(f)
    if len(by_step)<len(launches) or len(groups)>1:
        raise ValueError("Unexpected decision chronology")
    coverage=0.
    departures=[]
    before=0
    for event in launches:
        number=event["step"]
        q=by_step.get(number)
        if (not q or q.get("selected")!=event["selected"] or q.get("target")!=event["site"]
                or not q.get("proof",{}).get("ok") or not q["scores"][q["selected"]]["accepted"]
                or q["blocks"]<cfg["policy"]["min_rows"]):
            raise ValueError("Uncertified departure")
        sent,done,_,_=jobs[number-1]
        if not sent<=event["t"]<done:
            raise ValueError("Action after observable return")
        # The forecast was made before the response. Log even a wasted
        # visit. Successive quotes include common future work and cannot
        # be summed as if they were independent whole-mission benefits.
        gain=q["scores"][q["selected"]]["gain_s"]
        departures.append((number,event["site"],gain,number in used))
        if number not in used:
            continue
        before+=int(used[number]["exposure_before_return"])
        linked=evidence[event["site"]]
        if (linked["call"]<=number or linked["source"]!=used[number]["source"]
                or linked["camera"]<event["t"] or linked["returned"]>jobs[-1][1]):
            raise ValueError("Wrong camera or attribution")
        arrival=next((r for r in body if r[2]=="move" and r[0]>=event["t"]),None)
        shutter=next((r for r in body if r[2]=="photo" and r[0]==linked["camera"]),None)
        if not arrival or not shutter or arrival[3]!=event["site"] or shutter[3]!=event["site"]:
            raise ValueError("Wrong arrival")
        if (shutter[1]<=done)!=used[number]["exposure_before_return"]:
            raise ValueError("Exposure chronology disagrees")
        coverage+=sum(max(0.,min(done,b)-max(sent,a)) for a,b,_,_ in (arrival,shutter))
    if coverage>grade["overlap_s"]+.0001:
        raise ValueError("Excess overlap credit")
    capacity,slots=released_capacity(cfg,calls,jobs,body)
    probes=[tuple((v["view"],v["field"],v["image_id"]) for v in c["input"]["question_photos"])
            for c in calls if c["input"].get("question_photos")]
    widths=[len(c["input"].get("question_photos",[])) for c in calls]
    grant=next((v for v in decisions if v["event"]=="pair-delegation"),{})
    group=next(iter(groups),{})
    repaired=[r for r in decisions if r["event"]=="clarify-existing"]
    for r in repaired:
        current=calls[r["call"]-1]["input"]["question_photos"]
        original=calls[r["previous"]-1]["input"]["question_photos"]
        same=lambda t:(t["view"],t["image_id"])
        if not current or not {same(x) for x in current}<={same(x) for x in original}:
            raise ValueError("Supplement requested a new observation")
    preferred=first["planned_batch"]
    actual=next((w for w in widths if w),0)
    if (grant.get("accepted") and group.get("changed")
            and actual==preferred and not repaired and base["passed"]):
        raise ValueError("Unexecuted change")
    return dict(base,**first,first_observed_width=actual,groups_asked=sum(v>1 for v in widths),
                repeated_probe_sets=len(probes)-len(set(probes)),
                ready_leg_cap_s=round(capacity,6),ready_leg_count=slots,
                delegated=bool(grant.get("accepted")),group_checked=bool(group.get("scores")),
                group_changed=bool(group.get("changed")),width_status=group.get("why","none"),
                history_checks=sum("scores" in q for q in quotes),pending_jobs=len(by_step),
                supported_jobs=len({v["step"] for v in quotes if v.get("scores")}),
                revised=len(quotes)-len(by_step),
                exposure_overlap_s=round(coverage,6),adopted_before_return=before,
                launch_forecasts=" ".join("%d-%s-%.6f-%s"%(step,site,gain,"used" if use else "unused")
                                        for step,site,gain,use in departures),
                uncredited_launches=len(departures)-len(used),
                delay_elected=sum(r["selected"].startswith("delay:") for r in launches),
                postponed_sites=len({r["site"] for r in decisions if r["event"]=="postponed"}),
                handbacks=sum(r["event"]=="pair-handback" for r in decisions),
                extra_clarifications=len(repaired),recoveries=sum(d["event"]=="restore-after-advance" for d in decisions),
                full_report_rows=grade.get("audit_rows",grade["delivered"]),
                supplementary_rows=grade.get("secondary_rows",0))


def records():
    folders=[BASE/config(n)["id"] for n in PROSPECTIVE]
    manifests=[read(f/"registration.json") for f in folders]
    if (code_id(manifests)!=SNAPSHOT or len({r["world"] for r in manifests})!=len(manifests)
            or any(r["config"]!=config(n) for r,n in zip(manifests,PROSPECTIVE))):
        raise ValueError("Not the frozen development cohort")
    return [detail(n,m) for n in PROSPECTIVE for m in config(n)["order"]]


def verify(rows):
    labels=[(config(n)["id"],m) for n in PROSPECTIVE for m in config(n)["order"]]
    if labels!=[(r["group"],r["method"]) for r in rows]:
        raise ValueError("Incomplete or reordered matrix")
    for row in rows:
        n=int(row["group"][-2:])
        cfg=config(n)
        def get(k):
            v=int(row[k])
            if v<0:
                raise ValueError("Negative count")
            return v
        marks=row["roles"]
        if (not marks.startswith("E") or set(marks[1:])-{"R","C"} or len(marks)!=get("dispatched")
                or get("dispatched")>cfg["per_arm"] or get("controllers")!=marks.count("C")
                or get("readers")!=marks.count("R") or get("extra_clarifications")>1
                or abs(sum(float(row[k]) for k in COSTS)-float(row["elapsed_s"]))>.0001
                or get("first_observed_width")>4 or get("groups_asked")>get("readers")
                or get("early")>get("supported_jobs") or get("supported_jobs")>get("pending_jobs")
                or get("adopted_before_return")>get("adopted") or get("adopted")>get("early")
                or get("adopted")==0 and float(row["exposure_overlap_s"])
                or get("uncredited_launches")+get("adopted")!=get("early")
                or len(row["launch_forecasts"].split())!=get("early")
                or sum(q.endswith("-used") for q in row["launch_forecasts"].split())!=get("adopted")
                or get("repeated_probe_sets")>get("readers") or get("ready_leg_count")>get("readers")
                or not 0<=float(row["ready_leg_cap_s"])<=min(float(row["body_s"]),float(row["service_s"]))+.0001
                or get("recoveries")>get("early") or get("postponed_sites")>get("deferred")
                or get("full_report_rows")!=get("delivered")+get("supplementary_rows")
                or get("delivered")>get("required") or float(row["exposure_overlap_s"])>float(row["overlap_s"])+.0001
                or n!=35 and row["group_checked"]=="True"
                or row["group_changed"]=="True" and row["group_checked"]!="True"
                or row["method"]!="flexed" and (get("early") or row["delegated"]=="True")):
            raise ValueError("Inconsistent attribution "+str((n,row["method"])))
    return breakdown(rows)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--table",type=Path,default=PUBLIC)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    if args.write:
        save_table(args.table,records())
    rows=check_csv(args.table)
    outcome=verify(rows)
    if args.audit and rows!=[{k:str(v) for k,v in d.items()} for d in records()]:
        raise ValueError("Changed evidence")
    print(json.dumps(outcome,indent=2))
