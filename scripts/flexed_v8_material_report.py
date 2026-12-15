"""Verify V8 departures and their actual contribution on all four registered layouts."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_execution_roles import measure,breakdown,COSTS
from scripts.flexed_v8_generalization import code_id,config,ARM
from scripts.flexed_v8_material_protocol import GROUPS,files
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,check_csv
from scripts.flexed_v8_paired_report import literal_plan

PROTOCOL="9a29a9b6c4d63fd7bfefffc4e740a609d2b5bc7e770a61d436530e6b4c62a30b"
PUBLIC=Path("docs/FLEXED_V8_MATERIAL_METRICS.csv")


def verify_protocol(groups,protocol):
    manifests=[read(BASE/config(n)["id"]/"registration.json") for n in groups]
    if code_id(manifests)!=protocol or len(set(m["world"] for m in manifests))!=len(groups):
        raise ValueError("Unmatched code or world")
    for n,m in zip(groups,manifests):
        if m["config"]!=config(n):
            raise ValueError("Changed contract")
        files(m["config"],m)


def possibilities_at(cfg,events,request,event):
    """Classify work from the visible prefix only, before reading any result.

    Known-next work can be covered by an ordinary asynchronous controller.
    An item is not genuinely optional merely because it has a new ID.
    """
    from research.flexed_v8.mobile import Ledger
    from research.flexed_v8.dual_sensor import PairLedger
    from research.flexed_v8.paired_choice import Plan
    from scripts.flexed_v8_row import public_controls
    grant=next(e for e in events if e["event"]=="pair-delegation" and e["accepted"] and e["t"]<event["t"])
    schema=public_controls(cfg)["inspection"]
    dual=getattr(schema,"pair_sources",False)
    cls=PairLedger if dual else Ledger
    ledger=cls(tuple("S%d"%i for i in range(1,5)),"prefix",schema=schema)
    data=request["input"]
    for row in data.get("records",[]):
        fields=schema.fields(row,ledger.sites)
        if len(fields)!=1:
            raise ValueError("Unmeasured prefix field")
        k,value=fields[0]
        if k in ledger.rows:
            raise ValueError("Ambiguous visible prefix")
        ledger.rows[k]=row
    asked=tuple(q["view"] for q in data["question_photos"])
    results=set()
    # Use both conservatively when a historical log did not record a
    # follow-up batching preference. Require the actual request to match.
    for combine in (False,True):
        plan=Plan(tuple(grant["order"]),tuple(grant["follow"]),bool(grant["batch"]),combine,
                  True,True,True,getattr(schema,"single_target",False),(),"prefix",ledger.collective,not dual)
        for delayed in (False,True):
            if plan.next(ledger.facts,delayed)!=asked:
                continue
            for bits in plan.active_bits(ledger.facts):
                rest=plan.route(ledger.facts,bits,delayed)[1:]
                immediate=bool(rest and rest[0][0]==event["site"])
                required=any(event["site"] in part for part in rest)
                results.add((immediate,required))
    if not results:
        return "unclassified"
    if all(first for first,_ in results):
        return "known"
    if all(needed for _,needed in results):
        return "reordered"
    return "optional"


def departure_evidence(events,grade,calls,jobs,body,cfg):
    """One service may support two body legs, not two independent savings."""
    receipts={(r["step"],r["key"]):r for r in grade["adopted"]}
    if len(receipts)!=len(grade["adopted"]):
        raise ValueError("An exposure was credited twice")
    pending={}
    issued={}
    detail=[]
    overlap=0.
    unlinked=0.
    legs=Counter()
    for event in events:
        key=event.get("step"),event.get("site")
        step=key[0]
        if event["event"]=="selection" and event.get("stage") in ("pending","after-shutter"):
            pending[step]=event
        if event["event"]!="advance":
            continue
        q=pending.get(step,{})
        name=event["selected"]
        score=q.get("scores",{}).get(name,{})
        if (key in issued or not q.get("proof",{}).get("ok") or not score.get("accepted")
                or q["selected"]!=name or q["target"]!=key[1] or q["t"]>event["t"]
                or q["compute_s"]>cfg["policy"]["compute_ms"]*.001 or score["risk_delta"]>0
                or score["gain_s"]<=cfg["policy"]["margin"] or q["blocks"]<cfg["policy"]["min_rows"]):
            raise ValueError("No contemporaneous justified departure")
        sent,end,_,_=jobs[step-1]
        action=next((a for a in body if a[0]>=event["t"] and a[2]=="move"),None)
        if not action or action[3]!=key[1] or not sent<=event["t"]<=action[0]<end:
            raise ValueError("Motion did not begin on the outstanding job")
        if q["stage"]=="after-shutter":
            before=(step,event["origin"])
            source=next((v for v in events if v["event"]=="advance-photo" and
                           (v["step"],v["site"])==before and v["received"]<=q["t"]),None)
            if not source or before not in issued or event["origin"] not in q["preserved"]:
                raise ValueError("No previous shutter at second departure")
        issued[key]=name
        kind=name[0]
        effect=possibilities_at(cfg,events,calls[step-1],event)
        legs[effect]+=1
        legs[kind]+=1
        legs["second"]+=int(q["stage"]=="after-shutter")
        legs["later"]+=int(q["delayed"])
        used=receipts.get(key)
        if used:
            proof=grade["evidence"][key[1]]
            later=calls[proof["call"]-1]
            photo=next((a for a in body if a[0]==proof["camera"] and a[2]=="photo"),None)
            if (not photo or photo[3]!=key[1] or proof["call"]<=step
                    or proof["source"]!=used["source"] or proof["source"] not in shown_ids(later["input"])
                    or (photo[1]<=end)!=used["exposure_before_return"]):
                raise ValueError("No later bound judgment")
            overlap+=sum(max(0.,min(b,end)-max(a,sent)) for a,b,*_ in (action,photo))
            legs["credited_"+kind]+=1
            legs["credited_"+effect]+=1
        else:
            unlinked+=action[1]-action[0]
        detail.append(str(step)+"-"+kind+"-"+("used" if used else "uncredited"))
    if not set(receipts)<=set(issued) or overlap>grade["overlap_s"]+.0001:
        raise ValueError("Excess credit")
    return dict(local_legs=legs["P"],next_legs=legs["G"],second_legs=legs["second"],
                local_adopted=legs["credited_P"],next_adopted=legs["credited_G"],
                known_next=legs["known"],reordered_due=legs["reordered"],optional_legs=legs["optional"],
                unclassified=legs["unclassified"],optional_adopted=legs["credited_optional"],
                delayed_legs=legs["later"],evidenced_overlap_s=round(overlap,6),
                uncredited_motion_s=round(unlinked,6),commitments=" ".join(detail))


def record(n,method,version="material-01"):
    cfg=config(n)
    folder=BASE/cfg["id"]/method
    base=measure(n,method,version)
    grade=read(folder/"grade.json")
    log=folder/"private/robot"
    events=lines(log/"scheduler.jsonl")
    calls=lines(log/"model_calls.jsonl")
    jobs,body,_=clock_data(folder)
    item=departure_evidence(events,grade,calls,jobs,body,cfg)
    group=next((e for e in events if e.get("stage")=="grouping"),{})
    grant=next((e for e in events if e["event"]=="pair-delegation"),{})
    first=literal_plan(calls[0].get("output") or {},method)
    widths=[len(c["input"]["question_photos"]) for c in calls if c["input"].get("question_photos")]
    quotes=[e for e in events if e["event"]=="selection" and e.get("stage") in ("pending","after-shutter")]
    taken=[e for e in events if e["event"]=="consumed-material"]
    for event in taken:
        e=next((x for x in events if x["event"]=="material-released" and x["exposure"]==event["exposure"]),None)
        packet=calls[event["step"]-1]["input"]
        if not (e and e["captured"]<=e["t"]<=event["t"] and event["photo"]==e["photo"]
                and e["photo"] in shown_ids(packet) and e["photo"]!=packet.get("current_image_id")
                and packet["geometry"]["station"]!=event["site"]):
            raise ValueError("Inconsistent historical material")
    times=[e["compute_s"] for e in events if "compute_s" in e]
    # Before transport, the shared service can have setup latency. Keep
    # it in total elapsed time and publish only its aggregate duration.
    completed=(grade["return_home"] and grade["required"]==grade["delivered"] and
               not (set(grade["failures"])-{"failed-request"}) and
               (read(folder/"result.json").get("report") or {}).get("outcome")=="accepted")
    prep=[sum((c.get("preparation_seconds") or {}).values()) for c in calls]
    setup=sum(prep)
    if setup>base["other_s"]+.01:
        raise ValueError("Pre-dispatch and service clocks overlap")
    eligible={e["step"] for e in quotes if e.get("alternatives")}
    priced={e["step"] for e in quotes if any("gain_s" in v for v in e.get("scores",{}).values())}
    if not priced<=eligible:
        raise ValueError("Price without a proposal")
    return dict(base,**first,**item,delegated=bool(grant.get("accepted")),
                complete_except_transport=bool(completed),timeout_count=sum(
                    (c.get("error") or {}).get("code")=="timeout" for c in calls),
                preparation_s=round(setup,6),initial_prep_s=round(prep[0],6),
                without_prep_s=round(base["elapsed_s"]-setup,6),
                first_observed_width=widths[0] if widths else 0,question_widths=" ".join(map(str,widths)),
                width_changed=bool(group.get("changed")),width_status=group.get("why","none"),
                checked_jobs=len({v["step"] for v in quotes}),eligible_jobs=len(eligible),priced_jobs=len(priced),
                waiting_quotes=sum(e["selected"]=="W" for e in quotes),
                recalculated=len(quotes)-len({e["step"] for e in quotes}),
                archived_reads=len(taken),archived_delivered=sum(
                    grade["evidence"].get(e["site"],{}).get("source")==e["photo"] for e in taken),
                never_read=sum(e["event"]=="unused-material" for e in events),
                repairs=sum(e["event"]=="clarify-existing" for e in events),
                handbacks=sum(e["event"]=="pair-handback" for e in events),
                max_check_ms=round(max(times,default=0)*1000.,6),calculations=len(times),
                over_budget=sum(t>cfg["policy"]["compute_ms"]*.001 for t in times))

def build(groups=GROUPS,protocol=PROTOCOL,version="material-01"):
    verify_protocol(groups,protocol)
    return [record(n,m,version) for n in groups for m in config(n)["order"]]


def public(file=PUBLIC,groups=GROUPS,version="material-01"):
    rows=check_csv(file)
    if [(r["group"],r["method"]) for r in rows]!=[
            (config(n)["id"],m) for n in groups for m in config(n)["order"]]:
        raise ValueError("Missing comparison or wrong order")
    for r in rows:
        qty=lambda k:int(r[k])
        widths=list(map(int,r["question_widths"].split()))
        if (r["version"]!=version or not 0<=qty("priced_jobs")<=qty("eligible_jobs")<=qty("checked_jobs")
                or not 0<=qty("second_legs")<=min(qty("local_legs"),qty("next_legs"))
                or not 0<=qty("archived_delivered")<=qty("archived_reads")
                or not 0<=qty("local_adopted")<=qty("local_legs")
                or not 0<=qty("next_adopted")<=qty("next_legs")
                or not 0<=qty("optional_adopted")<=qty("optional_legs")
                or sum(qty(k) for k in ("known_next","reordered_due","optional_legs","unclassified"))!=qty("early")
                or qty("local_legs")+qty("next_legs")!=qty("early")
                or qty("local_adopted")+qty("next_adopted")!=qty("adopted")
                or r["complete_except_transport"] not in ("True","False")
                or r["passed"]=="True" and r["complete_except_transport"]!="True"
                or r["complete_except_transport"]=="True" and (
                    r["errors"] not in ("","failed-request") or r["returned"]!="True" or qty("delivered")!=qty("required"))
                or not 0<=qty("timeout_count")<=qty("failed_calls")
                or len(r["commitments"].split())!=qty("early")
                or float(r["evidenced_overlap_s"])>float(r["overlap_s"])+.00001
                or qty("repairs") not in (0,1) or qty("dispatched")>14
                or len(widths)!=qty("readers") or any(w not in (1,2,3,4) for w in widths)
                or len(r["roles"])!=qty("dispatched") or r["roles"].count("R")!=len(widths)
                or float(r["max_check_ms"])>float(r["decision_ms"])+.0001
                or not 0<=float(r["initial_prep_s"])<=float(r["preparation_s"])<=float(r["other_s"])+.01
                or abs(float(r["elapsed_s"])-float(r["preparation_s"])-float(r["without_prep_s"]))>.0001
                or abs(sum(float(r[k]) for k in COSTS)-float(r["elapsed_s"]))>.0001
                or r["method"]!="flexed" and (qty("early") or qty("checked_jobs") or r["delegated"]=="True")):
            raise ValueError("Inconsistent attribution or clock")
    return rows


def summary(rows):
    data=breakdown(rows)
    for method in ARM:
        arm=[r for r in rows if r["method"]==method]
        data["arms"][method]["complete_except_transport"]=sum(r["complete_except_transport"]=="True" for r in arm)
        data["arms"][method]["averages_all"]={
            k:mean(float(r[k]) for r in arm) for k in ("elapsed_s","restricted_s","wait_s",
                "dispatched","body_s","decision_ms","shots","overlap_s","preparation_s","without_prep_s")}
    arm=[r for r in rows if r["method"]=="flexed"]
    data["decisions"]={k:sum(int(r[k]) for r in arm) for k in ("checked_jobs","eligible_jobs",
       "priced_jobs","early","adopted","local_legs","local_adopted","second_legs","archived_reads",
       "archived_delivered","over_budget")}
    data["decisions"]["archived_in_strict"]=sum(int(r["archived_delivered"]) for r in arm if r["passed"]=="True")
    return data


def main():
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--table",type=Path,default=PUBLIC)
    args=parser.parse_args()
    if args.write:
        save_table(args.table,build())
    rows=public(args.table)
    if args.audit and rows!=[{k:str(v) for k,v in r.items()} for r in build()]:
        raise ValueError("Numerical rows do not match the sealed trials")
    print(json.dumps(summary(rows),indent=2))


if __name__=="__main__":
    main()
