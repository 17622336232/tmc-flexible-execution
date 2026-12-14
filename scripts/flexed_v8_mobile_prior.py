"""Add completed mobile observations to an earlier prior, never open a referee file."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_row_history import BASE,flight_history
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_report import check_attempts


def prior(groups,calibrations):
    path=BASE/"row-history-01.json"
    h=read(path)
    h["sources"][str(path)]=digest(path)
    mobile=[]
    entries=[]
    seen=set()
    clock_files=[BASE/c/"simulation/private/robot/flight.jsonl" for c in calibrations]
    for group in groups:
        directory=BASE/group
        cfg=read(directory/"registration.json")["config"]
        for method in cfg["order"]:
            f=directory/method
            if not f.exists():
                continue
            if not (f/"digests.json").is_file():
                raise ValueError("No unfinished trials in the historical profile")
            robot=f/"private/robot"
            flight=f/"private/flight/flight.jsonl"
            clock_files.append(flight)
            receipts=lines(robot/"model_calls.jsonl")
            sends=lines(robot/"sends.jsonl")
            check_attempts(sends,receipts,cfg["per_arm"])
            for file in (robot/"sends.jsonl",robot/"model_calls.jsonl",robot/"scheduler.jsonl"):
                if (file.name=="scheduler.jsonl" and not file.exists() and len(receipts)==1
                        and (receipts[0].get("error") or {}).get("code")=="timeout"
                        and str(file.relative_to(f)) not in read(f/"digests.json")):
                    # The first request never generated a scheduling callback.
                    # Its reservation, timeout and original raw RGB remain charged.
                    continue
                if digest(file)!=read(f/"digests.json")[str(file.relative_to(f))]:
                    raise ValueError("Historical dispatch changed")
                h["sources"][str(file)]=digest(file)
            # Use only observations on ordinary controller turns for a
            # forecast of its own next response. No site index enters the sample.
            if method not in ("original","common","prefetch","without-history","without-defer","flexed","without-merge"):
                continue
            seen_keys=set()
            for call in receipts:
                if call.get("error") and call["error"].get("code")!="timeout":
                    raise ValueError("Unresolved service error in mobile history")
                num=call["logical_job_attempt"]
                token=(group,method,num)
                if token in seen:
                    raise ValueError("Duplicate observation")
                seen.add(token)
                data=call["input"]
                if data.get("pending_surveys"):
                    # A paired duration is not a new independent single-image reading.
                    continue
                key=data["geometry"]["station"]
                if key=="H" and num==1:
                    entries.append(dict(block=group+"/"+method,
                         elapsed=call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"],
                         outcome="timeout" if call.get("error") else "complete"))
                if not key or key[0] not in ("S","D") or key in seen_keys:
                    continue
                seen_keys.add(key)
                attached=data["current_image_id"]
                meta=read(robot/(attached+".json"))
                if meta["key"]!=key or meta["sha256"]!=call["image_sha256"][-1]:
                    raise ValueError("Historical attachment mismatch")
                duration=call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"]
                rows=(call.get("output") or {}).get("records") or []
                # Non-report and repeated mentions do not create new triggers.
                outcome=None
                for row in rows:
                    if row.get("evidence_image_id")!=attached or row.get("object_id")!="S"+key[1:]:
                        continue
                    facts=row.get("facts") or {}
                    if key[0]=="S" and type(facts.get("cracked")) is bool:
                        outcome=facts["cracked"]
                    if key[0]=="D" and isinstance(facts.get("asset_id"),str) and facts["asset_id"].strip():
                        outcome=True
                mobile.append(dict(block=group+"/"+method,role=key[0],n=len(call["image_sha256"]),
                              duration=duration,outcome=outcome,
                              status="timeout" if call.get("error") else "complete" if outcome is not None else "incomplete"))
    legs,photos,failures=flight_history(clock_files)
    h["sources"].update({str(p):digest(p) for p in clock_files})
    h["legs"].extend(legs)
    h["photos"].extend(photos)
    h["failures"].extend(failures)
    h["mobile"]=mobile
    h["mobile_entries"]=entries
    if entries:
        h["entry_outage"]=max(h["entry_outage"],sum(v["outcome"]=="timeout" for v in entries)/len(entries))
    h["scope"]+=" Additional raw ordinary mobile returns keep phase, attachment count and joint trigger/duration. Repeated cabinet mentions are not additional independent samples. No scores or expected fields read."
    return h


def calibrated_surveys(h,directory):
    """Only sealed, historical aggregate field quality and service times.

    No simulator targets, verdict text, site identity, object values or source
    image are passed to the cost estimator. Repeated exposures share a token.
    """
    reg=read(directory/"registration.json")
    rows=read(directory/"summary.json")
    if (not reg.get("order") or [r["pair"] for r in rows]!=reg["order"]
            or len(rows)!=reg["max_sends"] or reg["model"]!="gpt-6.1-terra" or reg["effort"]!="medium"):
        raise ValueError("Incomplete calibration block")
    h["adjacent_surveys"]=[]
    for name in ("registration.json","summary.json"):
        h["sources"][str(directory/name)]=digest(directory/name)
    source_ids={}
    for row in rows:
        name=row["pair"]
        path=directory/name
        for rel,expected in read(path/"digests.json").items():
            if digest(path/rel)!=expected:
                raise ValueError("Changed paired calibration")
        h["sources"][str(path/"digests.json")]=digest(path/"digests.json")
        sends=lines(path/"sends.jsonl")
        records=lines(path/"model_calls.jsonl")
        errors=check_attempts(sends,records,1)
        r=records[0]
        spec=reg["inputs"][name]
        if (r["input"]!=spec["payload"] or r["image_sha256"]!=spec["images"]
                or r["instructions_sha256"]!=spec["prompt"] or len(spec["images"])!=3
                or abs(row["elapsed"]-r["return_monotonic_seconds"]+r["dispatched_monotonic_seconds"])>1e-5):
            raise ValueError("Unexpected paired request")
        tags=[source_ids.setdefault(hh,len(source_ids)) for hh in spec["images"][-2:]]
        if len(set(tags))!=2:
            raise ValueError("Duplicate image")
        h["adjacent_surveys"].append(dict(case=len(h["adjacent_surveys"]),sources=tags,duration=row["elapsed"],
                                           ok=not errors and row["strict"] and row["valid"]==2))
    return h


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("groups",nargs="+")
    parser.add_argument("--calibration",nargs="*",default=[])
    parser.add_argument("--paired-root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    data=prior(args.groups,args.calibration)
    if args.paired_root:
        data=calibrated_surveys(data,args.paired_root)
    write(args.out,data)
    print("Clocks",len(data["legs"]),len(data["photos"]),len(data["failures"]))
    print(Counter((r["role"],r["n"],r["status"]) for r in data["mobile"]))
