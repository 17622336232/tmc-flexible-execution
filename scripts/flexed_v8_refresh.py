"""Freeze read-only *older* native room costs before a new development block.

Accept all sealed native-like arms from the specified studies. For real
deferred readings add only the historical episode pass/fail bit, never a
field label. An unsuccessful joint handoff suspends this request class. It
does not establish that batching rather than perception caused the failure.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from research.flexed_v8.history import digest
from research.flexed_v8.evidence import Photo,Ledger,inspect_contract
from research.flexed_v8.referee import read,lines,where
from scripts.flexed_v8_diagnostics import write

def dropped_metadata(row,result,reg):
    """Classify only a sealed *failure*. No unrecognized reply may supply
    facts, authorize actions, trigger retransmission or be called successful.
    The old transport logged a common reject() location for two shapes.
    """
    e=row.get("error") or {}
    failure=result.get("error") or {}
    if (row.get("output") or result.get("external") or e.get("type")!="TransportError"
            or e.get("code")!="unsupported_output" or e.get("status")!=200
            or any(e.get(k)!=failure.get(k) for k in ("code","type","status"))):
        return False
    detail=e.get("diagnostic")
    if detail is not None:
        return detail in ("metadata_stage_type","metadata_stage_unknown")
    # Use line numbers only with the verified historical implementation.
    # Explicit blocking and refusals have separate exception paths.
    legacy="4a2c7c2896070d5fb956baf5caa9c306f468000f5ada3f5c46f2cb87241fd329"
    return (reg["files"].get("bridge/uav_bridge/responses_transport.py")==legacy
            and failure.get("trace",[])[-2:]==[["responses_transport.py",266,"_metadata_event"],
                                                ["responses_transport.py",251,"reject"]])


def record_observed(model,task,rows,anchor,block,method,robot,passed):
    """Gate rows are what the model actually saw and said, not hidden annotations."""
    contract=inspect_contract(task)
    if contract is None:
        return
    ledger=Ledger(contract,"frozen")
    for i,row in enumerate(rows):
        output=row.get("output")
        if not isinstance(output,dict) and "receipt_workloads" not in model:
            continue
        data=row["input"]
        ids=[v["image_id"] for v in data["recent_images"]]+[data["current_image_id"]]
        photos=[]
        for key,value in zip(ids,row["image_sha256"]):
            meta=read(robot/(key+".json"))
            if meta["sha256"]!=value or digest(robot/(key+".jpg"))!=value:
                raise ValueError("Historical source digest mismatch")
            photos.append(Photo(key,where(meta,anchor),value,meta["ros_stamp"],"frozen"))
        if len(ids)!=len(photos):
            raise ValueError("Historical attachments not bound")
        t=row["dispatched_monotonic_seconds"]
        binding=ledger.bind(photos,t,"frozen")
        before=set(ledger.facts)
        # Identify the comparison set BEFORE examining the incoming answer.
        # Preserve eligible pair opportunities with only one or zero answers.
        candidate=None
        if ("receipt_workloads" in model and i==1 and len(photos)==2 and binding
                and not ledger.conflict and not ledger.unbound):
            here,there=photos
            open_work=contract.remaining(ledger.facts)
            by_view={p.view:[q.name for q in open_work
                         if q.view==p.view and q.name in binding["allowed"]] for p in photos}
            if (len(by_view[here.view])==1 and len(by_view[there.view])==1
                    and any(q.name==by_view[here.view][0] and q.gate for q in open_work)):
                candidate=dict(first=[here.view,by_view[here.view][0]],
                              second=[there.view,by_view[there.view][0]] if there.view!=here.view else None)
        accepted=set(ledger.accept(binding,output if isinstance(output,dict) else {},
                           row["return_monotonic_seconds"],"frozen"))-before
        if candidate:
            expected={candidate["first"][1]:photos[0].name}
            if candidate["second"]:
                expected[candidate["second"][1]]=photos[1].name
            # For a same-view repeated read either attached frame can support
            # the original field. For a co-read require both exact sources.
            complete=(not row.get("error") and set(expected)<=accepted and
                (not candidate["second"] or (passed and all(ledger.sources[k][0]==v for k,v in expected.items()))))
            model["receipt_workloads"].append(dict(**candidate,block=block,method=method,
                seconds=row["return_monotonic_seconds"]-t,complete=bool(complete)))
        if len(accepted)==2 and len({ledger.sources[name][0] for name in accepted})==2:
            # An already closed development delivery may supply a cohort-level
            # success flag. Never import a label, target answer, or its mask.
            views=sorted(contract.fields[k].view for k in accepted)
            model.setdefault("joint_history",[]).append(dict(n=len(photos),views=views,
                seconds=row["return_monotonic_seconds"]-t,complete=passed,
                block=block,method=method))
        if accepted:
            model.setdefault("medium_events",[]).append(dict(block=block,method=method,
                key=block+"/"+method+"/"+str(i),seconds=row["return_monotonic_seconds"]-t,n=len(photos),
                answers={k:ledger.facts[k] for k in sorted(accepted)},
                views={k:contract.fields[k].view for k in sorted(accepted)}))


def refresh(prior,roots,*,receipt_workloads=False):
    model=read(prior)
    if receipt_workloads:
        if "receipt_workloads" in model:
            raise ValueError("Create a new profile from the original calibration")
        model["receipt_workloads"]=[]
    parents=model["artifacts"]
    parents[str(prior)]=digest(prior)
    # Early timing-only pilots predate request-phase metadata. Recover
    # the phase from their exact sealed dispatch order, never from a label.
    legacy={r["key"]:r for r in model["medium"] if "phase" not in r}
    for file,sig in list(parents.items()):
        path=Path(file)
        if not legacy or path.name!="model_calls.jsonl" or "medium-calibration-01" not in path.parts:
            continue
        if digest(path)!=sig:
            raise ValueError("Changed calibration receipt")
        for i,r in enumerate(lines(path)):
            k=path.parts[-5]+str(i)
            if k in legacy:
                row=legacy.pop(k)
                if (row["duration"]!=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
                        or not row["ok"] or not r.get("output") or r.get("error")):
                    raise ValueError("Unverified pilot attempt")
                row.update(phase="entry" if i==0 else "continuation",status="complete")
    old_keys={q["key"] for q in model["medium"]}
    deferred=[]
    def registered(path,fn):
        if not path.is_file() or str(path) in parents:
            raise ValueError("Missing or repeated history source")
        parents[str(path)]=digest(path)
        return fn(path)
    for root in roots:
        reg=registered(root/"registration.json",read)
        if (reg["config"]["model"]!="gpt-6.1-terra" or reg["config"]["effort"]!="medium"
                or any("house" not in c for c in reg["config"]["cases"])):
            raise ValueError("Do not mix timing strata")
        for case,method in reg["arm_order"]:
            if method not in ("original","common","flexed"):
                continue
            ep=root/case/method
            history=ep/"private/robot"
            block=root.name+"/"+case
            result=registered(ep/"result.json",read)
            anchor=result["anchor"]
            initial=digest(history/"onboard_0001.jpg")
            observed={"正面"}
            local=model.setdefault("view_costs",{}).setdefault(initial,{"moves":{},"revisits":{},"captures":[]})
            tour=dict(moves={},revisits={},captures=[])
            for row in registered(history/"physical.jsonl",lines):
                elapsed=row["end"]-row["start"]
                if not row["ok"]:
                    model["archival_motion"]["fail"]+=1
                elif row["kind"]=="photo":
                    model["captures"].append(elapsed)
                    local["captures"].append(elapsed)
                    tour["captures"].append(elapsed)
                else:
                    a,b=(where(row[k],anchor) for k in ("before","after"))
                    if a and b and a!=b:
                        model["motions"].setdefault(a+b,[]).append(elapsed)
                        local["moves" if b not in observed else "revisits"].setdefault(a+b,[]).append(elapsed)
                        tour["moves" if b not in observed else "revisits"][a+b]=elapsed
                        observed.add(b)
            if tour["moves"] and tour["captures"]:
                local.setdefault("tours",[]).append(tour)
            rows=registered(history/"model_calls.jsonl",lines)
            if len(rows)!=len(registered(history/"sends.jsonl",lines)):
                raise ValueError("Missing or duplicated receipt")
            for i,row in enumerate(rows):
                if row["model"]!="gpt-6.1-terra" or row["reasoning_effort"]!="medium":
                    raise ValueError("Mismatched service")
                key=block+"/"+method+"/"+str(i)
                if key in old_keys:
                    raise ValueError("Duplicate unit")
                old_keys.add(key)
                seconds=row["return_monotonic_seconds"]-row["dispatched_monotonic_seconds"]
                error=row.get("error") or {}
                ok=bool(row.get("output")) and not error
                pure_timeout=(error.get("code")=="timeout" and error.get("status") is None
                              and error.get("type")=="TransportError"
                              and seconds>=.95*reg["config"]["per_request"])
                model["medium"].append(dict(key=key,block=block,n=len(row["image_sha256"]),
                     duration=seconds,ok=ok,phase="entry" if i==0 else "continuation",
                     status="complete" if ok else "timeout" if pure_timeout else
                            "invalid_metadata" if dropped_metadata(row,result,reg) else "unresolved"))
            task=next(c for c in reg["config"]["cases"] if c["id"]==case)["instruction"]
            passed=registered(ep/"grade.json",read)["strict"]
            record_observed(model,task,rows,anchor,block,method,history,passed)
            if method=="flexed":
                events=registered(history/"flex.jsonl",lines)
                starts=[e["t"] for e in events if e["event"]=="defer-unsent"]
                # Use episode pass solely to gate prior task support. No
                # assessment data at all from the next run is accepted here.
                for t in starts:
                    receipt=next((r for r in rows if r["dispatched_monotonic_seconds"]>t),None)
                    seconds=None
                    if receipt is not None:
                        seconds=receipt["return_monotonic_seconds"]-receipt["dispatched_monotonic_seconds"]
                    deferred.append(dict(ok=bool(passed and seconds is not None),seconds=seconds))
    model["pair"].extend(deferred)
    model["phase_clock"]=all(x.get("phase") in ("entry","continuation") for x in model["medium"])
    model["update"]={"studies":[p.name for p in roots],"new_joint":len(deferred),
        "joint_completed":sum(row["ok"] for row in deferred),
        "policy":"Failed deferred delivery suspends the class. No diagnosis of a causal effect."}
    return model

def add_revisits(model,root):
    """Load *completed earlier* motion-only calibration. Never mix first and repeat."""
    from scripts.flexed_v8_returns import registration,summarize
    reg=read(root/"registration.json")
    data=read(root/"summary.json")
    if reg!=registration() or summarize(root,reg)!=data or data["sends"]:
        raise ValueError("Inconsistent camera calibration")
    if str(root/"summary.json") in model["artifacts"]:
        raise ValueError("Duplicate calibration")
    model["artifacts"][str(root/"summary.json")]=digest(root/"summary.json")
    for key,state in data["states"].items():
        local=model["view_costs"].get(key)
        for leg,durations in state["repeat"].items():
            model.setdefault("repeat_samples",{}).setdefault(leg,[]).extend(durations)
            if local is not None:
                local["revisits"].setdefault(leg,[]).extend(durations)
    return model


def add_two_view_calibration(model):
    from scripts.flexed_v8_joint_calibration import ROOT,CASES,assess
    lock=read(ROOT/"registration.json")
    rows=[assess(x,lock) for x in CASES]
    if rows!=read(ROOT/"summary.json") or len(rows)!=2:
        raise ValueError("Both fixed pair attempts are required")
    for name in ("registration.json","summary.json"):
        p=ROOT/name
        if str(p) in model["artifacts"]:
            raise ValueError("Duplicate joint calibration")
        model["artifacts"][str(p)]=digest(p)
    for row in rows:
        model.setdefault("joint_history",[]).append(dict(n=2,views=sorted(["正面","左侧"]),
            seconds=row.get("seconds",0.),complete=row["strict"],method="fixed",
            block=ROOT.name+"/"+row["id"]))
    return model

if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("prior",type=Path)
    ap.add_argument("roots",nargs="+",type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--revisits",type=Path)
    ap.add_argument("--add-fixed",action="store_true")
    ap.add_argument("--receipt-workloads",action="store_true")
    args=ap.parse_args()
    model=refresh(args.prior,args.roots,receipt_workloads=args.receipt_workloads)
    if args.revisits:
        add_revisits(model,args.revisits)
    if args.add_fixed:
        add_two_view_calibration(model)
    write(args.out,model)
    print("medium",len(model["medium"]),model["update"])
    print("median seconds", {k:round(median(v),3) for k,v in model["motions"].items()})
