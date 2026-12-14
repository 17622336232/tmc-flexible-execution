"""Attach two successive read clocks, with terminal interruptions retained.

The input prior predates the development layout under study. No grades,
layout generator, hidden field or image label enters the price vector.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_prior import pending_details
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_diagnostics import write


def include_joint(h,groups):
    """Keep field quality and terminal transport outages as separate events.

    Class at issuance is decided from prior obligations. The current response
    can validate attachment binding, but cannot define inclusion. No scene
    label, identifier value or task score leaves this function.
    """
    from scripts.flexed_v8_mobile_resume import terminal_timeout,terminal_disconnect
    from scripts.flexed_v8_report import check_attempts
    from research.flexed_v8.mobile import resolve_station
    if "online_pair_trials" in h:
        raise ValueError("Repeated calibration")
    slots=[]
    for group in groups:
        reg=BASE/group/"registration.json"
        cfg=read(reg)["config"]
        if (group!=cfg["id"] or not group.startswith("row-dev") or cfg["study"]!="development"
                or cfg.get("calibration_cracks") is not None
                or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"):
            raise ValueError("No held-out or unrelated histories")
        for name in cfg["order"]:
            ep=reg.parent/name
            if not ep.exists() and group=="row-dev01" and name!="original":
                continue
            check=verified(ep)
            path=check("private/robot/model_calls.jsonl")
            if h["sources"].get(str(path))!=digest(path):
                raise ValueError("Changed prior")
            calls=lines(path)
            for i,call in enumerate(calls,1):
                payload=call["input"]
                fields=payload.get("pending_details")
                if not fields:
                    continue
                sends=lines(check("private/robot/sends.jsonl"))
                check_attempts(sends,calls,cfg["per_arm"])
                journal=lines(check("private/robot/scheduler.jsonl"))
                receipts={e["call"]:e for e in journal if e["event"]=="receipt"}
                before=receipts[i-1]
                targets=[f["station"] for f in fields]
                keys=[f["image_id"] for f in fields]
                at=call["dispatched_monotonic_seconds"]
                t=call["return_monotonic_seconds"]-at
                if (before["t"]>at or not 0<t<=48 or call["logical_job_attempt"]!=i
                        or len(fields)!=2 or len(set(keys))!=2 or len(set(targets))!=2
                        or len(call["image_sha256"])!=3 or payload["current_image_id"]!=keys[-1]
                        or any(k not in before["remaining"] or not k.startswith("D") for k in targets)
                        or before["conflict"] or before["violations"]):
                    raise ValueError("Unmatched prior pair")
                pics=exposures(check,call)
                if [p["key"] for p in pics.values()]!=["H"]+targets:
                    raise ValueError("Changed photo order")
                for f in fields:
                    src=f["object_id"]
                    tag=f["image_id"]
                    if (src!="S"+f["station"][1:] or f["field"]!="asset_id"
                            or pics[tag]["key"]!=f["station"] or not any(
                            j<i and src in e["accepted"] and e["t"]<=pics[tag]["camera_begin"]
                            and any(row.get("object_id")==src and
                                    row.get("facts",{}).get("cracked") is True and
                                    row.get("evidence_image_id") in e["source_ids"]
                                    for row in calls[j-1]["output"].get("records",[]))
                            for j,e in receipts.items())):
                        raise ValueError("No earlier grant for the exposure")
                terminal=set(before["remaining"])==set(targets)
                error=call.get("error") or {}
                if error:
                    outcome=check("result.json")
                    h["sources"][str(outcome)]=digest(outcome)
                    valid={"timeout":terminal_timeout,"network_error":terminal_disconnect}.get(error["code"])
                    if (not valid or i!=len(calls)
                            or not valid(read(outcome),calls,len(sends),cfg["per_request"])):
                        raise ValueError("Unresolved service failure")
                    status=error["code"]
                else:
                    offer=call["output"]
                    new=receipts[i]
                    bound=not new["violations"] and not new["conflict"] and all(
                        f["station"] in new["accepted"] and len([v for v in offer.get("records",[])
                        if v.get("object_id")==f["object_id"] and
                        v.get("evidence_image_id")==f["image_id"] and
                        isinstance(v.get("facts",{}).get("asset_id"),str) and
                        v["facts"]["asset_id"].strip()])==1 for f in fields)
                    a=offer.get("action") or {}
                    g=resolve_station(a.get("goal"),payload["scene_conditions"]["service_poses"])
                    closed=(not new["remaining"] and i==len(calls) and a.get("type")=="move"
                            and g=="H" and bool(offer.get("report")))
                    status="unbound" if not bound else "continued" if terminal and not closed else "complete"
                slots.append(dict(layout=group,block=name,call=i,duration=t,terminal=terminal,
                                  status=status,images=len(call["image_sha256"])))
    if len({(x["layout"],x["block"],x["call"]) for x in slots})!=len(slots):
        raise ValueError("Repeated online request")
    h["online_pair_trials"]=slots
    return h


def clocks(path):
    h=read(path)
    if "read_pairs" in h or any("row-pressure" in p for p in h["sources"]):
        raise ValueError("Use a sealed ordinary history before the target layout")
    samples=[]
    seen=set()
    for event in h["two_released"]:
        key=event["group"],event["block"],event["call"]
        folder=BASE/key[0]/key[1]
        if key in seen or not key[0].startswith("row-dev") or event not in pending_details(folder):
            raise ValueError("Duplicated or unmatched initial event")
        seen.add(key)
        file=verified(folder)
        def entries(name):
            src=file("private/robot/"+name+".jsonl")
            if h["sources"].get(str(src))!=digest(src):
                raise ValueError("Unfrozen read source")
            return lines(src)
        calls=entries("model_calls")
        journal=entries("scheduler")
        receipts={e["call"]:e for e in journal if e["event"]=="receipt"}
        index=event["call"]
        due=receipts[index-1]["remaining"]
        if len(due)!=2 or not all(k.startswith("D") for k in due):
            raise ValueError("Unresolved prerequisite")
        row=dict(layout=key[0],block=key[1],call=index,times=[],images=[],status="unsupported")
        done=[]
        for ordinal in (index,index+1):
            if len(calls)<ordinal:
                break
            q=calls[ordinal-1]
            inp=q["input"]
            site=inp["geometry"]["station"]
            src=inp["current_image_id"]
            if (site not in due or site in done or inp.get("pending_details") or inp.get("pending_recheck")
                    or exposures(file,q)[src]["key"]!=site):
                break
            elapsed=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
            if (not 0<elapsed<=48 or ordinal==index and elapsed!=event["duration"] or
                    ordinal>index and q["dispatched_monotonic_seconds"]<calls[ordinal-2]["return_monotonic_seconds"]):
                raise ValueError("Disputed consecutive service clock")
            row["times"].append(elapsed)
            row["images"].append(len(q["image_sha256"]))
            if q.get("error"):
                code=q["error"]["code"]
                if code not in ("timeout","network_error") or q.get("output") or ordinal!=len(calls):
                    raise ValueError("Not a terminal interruption")
                row.update(status=code)
                break
            r=receipts[ordinal]
            reply=q["output"]
            if (site not in r["accepted"] or r["violations"] or r["conflict"] or
                src not in r["source_ids"] or not any(
                    z.get("object_id")=="S"+site[1:] and z.get("evidence_image_id")==src
                    and z.get("facts",{}).get("asset_id") for z in reply.get("records",()))):
                break
            done.append(site)
            if len(done)==1:
                if event["status"]!="continues" or r["remaining"]!=[k for k in due if k!=site]:
                    break
            elif (not r["remaining"] and ordinal==len(calls) and
                    reply.get("action",{}).get("goal")=="H" and reply.get("report")):
                row.update(status="complete")
        samples.append(row)
    if len(samples)!=len(h["two_released"]):
        raise ValueError("Missing read pairs")
    h["read_pairs"]=samples
    h["sources"][str(path)]=digest(path)
    h["sources"][str(Path(__file__))]=digest(Path(__file__))
    return h


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("history",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=clocks(a.history)
    write(a.out,data)
    print(Counter((r["status"],len(r["times"])) for r in data["read_pairs"]))
