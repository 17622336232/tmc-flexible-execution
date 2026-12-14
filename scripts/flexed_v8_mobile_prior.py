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


def settled_turn(data,prior,receipt):
    """Classify by the input visible at issue, never by the new reply.

    After a record-only action the next picture can be from the same
    pose. A bound earlier field is no longer a new reading obligation.
    Explicit rechecks and conflicting evidence do not use this route.
    """
    if (not prior or not receipt or receipt["conflict"] or receipt["violations"]
            or any(data.get(k) for k in ("pending_surveys","pending_recheck","pending_details"))
            or (prior.get("output") or {}).get("action")!={"type":"record"}):
        return False
    k=data["geometry"]["station"]
    if (not k or not k.startswith(("S","D")) or k!=prior["input"]["geometry"]["station"]
            or k not in receipt["accepted"] or k in receipt["remaining"]):
        return False
    field="cracked" if k[0]=="S" else "asset_id"
    obj="S"+k[1:]
    def evidence(rows):
        return [(r["evidence_image_id"],r["facts"][field]) for r in rows if
                r.get("object_id")==obj and field in r.get("facts",{})]
    before=evidence(prior["output"].get("records",[]))
    if len(before)!=1 or before!=evidence(data.get("records",[])):
        return False
    image,value=before[0]
    return bool(image in receipt["source_ids"] and image!=data.get("current_image_id")
        and (type(value) is bool if field=="cracked" else isinstance(value,str) and value.strip()))


def prior(groups,calibrations):
    path=BASE/"row-history-01.json"
    h=read(path)
    h["sources"][str(path)]=digest(path)
    mobile=[]
    continuations=[]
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
            if method not in ("original","common","prefetch","without-history","without-defer","flexed","without-merge","without-transit","without-detail-merge","without-sweep","without-survey-transit","marginal-survey","without-variable","early-group","without-ordered","without-released-order",
                              "nearest-release","priority-first","stationary-first"):
                continue
            seen_keys=set()
            prior_steps={s["call"]:s for s in lines(robot/"scheduler.jsonl") if s["event"]=="receipt"}
            for index,call in enumerate(receipts):
                code=(call.get("error") or {}).get("code")
                if code=="network_error":
                    from scripts.flexed_v8_mobile_resume import terminal_disconnect
                    record=f/"result.json"
                    if (digest(record)!=read(f/"digests.json")["result.json"]
                            or not terminal_disconnect(read(record),receipts,len(sends),cfg["per_request"])):
                        raise ValueError("Unconfirmed network interruption")
                elif call.get("error") and code!="timeout":
                    raise ValueError("Unresolved service error in mobile history")
                num=call["logical_job_attempt"]
                token=(group,method,num)
                if token in seen:
                    raise ValueError("Duplicate observation")
                seen.add(token)
                data=call["input"]
                if data.get("pending_surveys") or data.get("pending_recheck") or data.get("pending_details"):
                    # A paired duration is not a new independent single-image reading.
                    continue
                key=data["geometry"]["station"]
                prior_step=prior_steps.get(index)
                if index and settled_turn(data,receipts[index-1],prior_step):
                    if (prior_step["t"]>call["dispatched_monotonic_seconds"] or
                            receipts[index-1]["return_monotonic_seconds"]>prior_step["t"]):
                        raise ValueError("Continuation before its receipt")
                    continuations.append(dict(block=group+"/"+method,call=num,
                        duration=call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"],
                        role=key[0],n=len(call["image_sha256"]),status=code or "returned",
                        still_due=len(prior_step["remaining"]),previously_counted=key not in seen_keys))
                    seen_keys.add(key)
                    continue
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
                              status=code if code else "complete" if outcome is not None else "incomplete"))
    legs,photos,failures=flight_history(clock_files)
    h["sources"].update({str(p):digest(p) for p in clock_files})
    h["legs"].extend(legs)
    h["photos"].extend(photos)
    h["failures"].extend(failures)
    h["mobile"]=mobile
    h["continuation_turns"]=continuations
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


def include_returned_packets(h,groups):
    """Refresh the paired clock using already sealed, solicited survey reads.

    Identity is used locally to keep repeated sources together. No values,
    camera bytes, access details or cabinet numbers enter the timing prior.
    The receipt check measures two bound answers, not correctness on an
    unobserved task. Mixed spontaneous D + S turns never calibrate S + S.
    """
    rows=h["adjacent_surveys"]
    offset=1+max((k for row in rows for k in row["sources"]),default=-1)
    tagged={}
    for group in groups:
        root=BASE/group
        cfg=read(root/"registration.json")["config"]
        for arm in cfg["order"]:
            ep=root/arm
            if not ep.exists():
                continue
            seal=read(ep/"digests.json")
            folder=ep/"private/robot"
            f=folder/"model_calls.jsonl"
            if digest(f)!=seal["private/robot/model_calls.jsonl"]:
                raise ValueError("Changed earlier job")
            jobs=lines(f)
            if not any(q["input"].get("pending_surveys") for q in jobs):
                continue
            log=folder/"scheduler.jsonl"
            if digest(log)!=seal["private/robot/scheduler.jsonl"]:
                raise ValueError("Changed receipt log")
            h["sources"][str(log)]=digest(log)
            replies={r["call"]:r for r in lines(log) if r["event"]=="receipt"}
            for i,q in enumerate(jobs,1):
                packet=q["input"].get("pending_surveys")
                if not packet:
                    continue
                width=len(packet)
                if (width not in (2,3) or len(q["image_sha256"])!=width+1 or
                        cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"):
                    raise ValueError("Wrong historical packet class")
                actual=[r["image_id"] for r in q["input"]["recent_images"]]+[q["input"]["current_image_id"]]
                names=[r["station"] for r in packet]
                if (len(set(names))!=width or any(abs(int(y[1:])-int(x[1:]))!=1 for x,y in zip(names,names[1:])) or
                        actual[-width:]!=[r["image_id"] for r in packet] or
                        any(not r["station"].startswith("S") or r["field"]!="cracked" for r in packet)):
                    raise ValueError("Nonconforming historical packet")
                keys=[]
                for field,blob in zip(packet,q["image_sha256"][-width:]):
                    meta=folder/(field["image_id"]+".json")
                    frame=folder/(field["image_id"]+".jpg")
                    if (digest(meta)!=seal[str(meta.relative_to(ep))] or digest(frame)!=blob
                            or read(meta)["key"]!=field["station"] or read(meta)["sha256"]!=blob):
                        raise ValueError("Reused unbound historical exposure")
                    keys.append(tagged.setdefault(blob,offset+len(tagged)))
                if len(set(keys))!=width:
                    raise ValueError("Distinct survey exposures required")
                done=set(replies.get(i,{}).get("accepted",[]))
                answers=(q.get("output") or {}).get("records") or []
                bound=all(any(r.get("object_id")==field["station"] and
                         r.get("evidence_image_id")==field["image_id"] and
                         type((r.get("facts") or {}).get("cracked")) is bool for r in answers) for field in packet)
                elapsed=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
                error=q.get("error") or {}
                returned=bool(not error and q.get("output"))
                binding=bool(returned and set(names)<=done and bound)
                # A charged, verified cutoff is neither a successful fast
                # answer nor evidence that an image was read incorrectly.
                deadline=False
                if error.get("code")=="timeout" and i==len(jobs) and not q.get("output"):
                    from scripts.flexed_v8_mobile_resume import terminal_timeout
                    path=ep/"result.json"
                    if digest(path)!=seal["result.json"]:
                        raise ValueError("Changed outcome")
                    sends=lines(folder/"sends.jsonl")
                    check_attempts(sends,jobs,cfg["per_arm"])
                    deadline=terminal_timeout(read(path),jobs,len(sends),cfg["per_request"])
                status=("deadline" if deadline else "transport" if error else
                        "bound" if binding else "unbound")
                dest=rows if width==2 else h.setdefault("triple_surveys",[])
                dest.append(dict(case=len(dest),sources=keys,source_kind="returned-packet",
                            duration=elapsed,group=group,returned=returned,binding=binding if returned else None,
                            status=status,ok=binding))
    h["scope"]+=" Earlier solicited S + S costs include incompleteness and distinguish an expired request from an unbound receipt. D + S and hidden answers are excluded."
    return h


def pending_details(folder):
    """Past timing and action class only. Never consult hidden field values."""
    robot=folder/"private/robot"
    seals=read(folder/"digests.json")
    calls=robot/"model_calls.jsonl"
    journal=robot/"scheduler.jsonl"
    if digest(calls)!=seals["private/robot/model_calls.jsonl"]:
        raise ValueError("Changed earlier calls")
    jobs=lines(calls)
    if not journal.exists() and len(jobs)==1 and jobs[0].get("error"):
        return []
    if digest(journal)!=seals["private/robot/scheduler.jsonl"]:
        raise ValueError("Changed earlier observations")
    receipts={e["call"]:e for e in lines(journal) if e["event"]=="receipt"}
    result=[]
    for i,q in enumerate(jobs,1):
        previous=receipts.get(i-1,{})
        todo=previous.get("remaining",[])
        origin=q["input"]["geometry"]["station"]
        if (q["input"].get("pending_details") or q["input"].get("pending_recheck")
                or not previous.get("offer") or origin not in todo or len(todo)!=2
                or len(set(todo))!=2 or not all(k.startswith("D") for k in todo)):
            continue
        target=next(k for k in todo if k!=origin)
        action=(q.get("output") or {}).get("action") or {}
        continued=(action.get("type")=="move" and action.get("goal")==target
                and origin in receipts.get(i,{}).get("accepted",[])
                and receipts[i]["remaining"]==[target] and receipts[i].get("offer"))
        error=q.get("error")
        if error and error["code"] not in ("timeout","network_error"):
            raise ValueError("Unexpected transport status")
        result.append(dict(group=folder.parent.name,block=folder.name,call=i,
                duration=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"],
                status=error["code"] if error else "continues" if continued else "restore"))
    return result


def include_detail_history(h,groups):
    samples=[]
    for group in groups:
        root=BASE/group
        cfg=read(root/"registration.json")["config"]
        for arm in cfg["order"]:
            if arm in ("original","srdrone","typefly") or not (root/arm).exists():
                continue
            samples.extend(pending_details(root/arm))
    if len({(r["group"],r["block"],r["call"]) for r in samples})!=len(samples):
        raise ValueError("Repeated detail sample")
    h["two_released"]=samples
    print("Two released details",Counter(r["status"] for r in samples))
    return h


def calibrated_details(h,directory):
    """Only return timing, prefix grouping and aggregate validation, never identities."""
    from scripts.flexed_v8_detail_photos import metered,ROOT
    if directory.resolve()!=ROOT.resolve():
        raise ValueError("Expected the registered released-detail assay")
    path=directory/"registration.json"
    frozen=read(path)
    record=directory/"summary.json"
    if not record.exists():
        raise ValueError("No closed calibration")
    grades=read(record)
    calls=metered(frozen)
    if (len(grades)!=frozen["max_sends"] or len(grades)!=len(calls)
            or any(q["group"]!=g or q["elapsed"]!=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
                   or q["error"]!=(r.get("error") or {}).get("code") for q,(g,r) in zip(grades,calls))):
        raise ValueError("Detail calibration is incomplete or has drifted")
    h["sources"].update({str(p):digest(p) for p in (path,record)})
    # Do not include target names, expected answers, photos, or any trial-specific
    # labels. Failure quality is a common veto on this class, never per sample.
    h["released_detail_pairs"]=[dict(group=i,duration=q["elapsed"],ok=q["strict"])
                                for i,q in enumerate(grades)]
    return h


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("groups",nargs="+")
    parser.add_argument("--calibration",nargs="*",default=[])
    parser.add_argument("--paired-root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--online-packets",action="store_true")
    parser.add_argument("--detail-history",action="store_true")
    parser.add_argument("--detail-root",type=Path)
    args=parser.parse_args()
    data=prior(args.groups,args.calibration)
    if args.paired_root:
        data=calibrated_surveys(data,args.paired_root)
    if args.online_packets:
        if not args.paired_root:
            parser.error("Include the fixed calibration as well")
        data=include_returned_packets(data,args.groups)
        print("Paired timing observations",len(data["adjacent_surveys"]))
    if args.detail_history:
        data=include_detail_history(data,args.groups)
    if args.detail_root:
        data=calibrated_details(data,args.detail_root)
        print("Terminal detail clocks",len(data["released_detail_pairs"]))
    write(args.out,data)
    print("Clocks",len(data["legs"]),len(data["photos"]),len(data["failures"]))
    print(Counter((r["role"],r["n"],r["status"]) for r in data["mobile"]))
