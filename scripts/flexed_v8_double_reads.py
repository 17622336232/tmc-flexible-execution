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
