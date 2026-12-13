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

def record_observed(model,task,rows,anchor,block,method,robot):
    """Gate rows are what the model actually saw and said, not hidden annotations."""
    contract=inspect_contract(task)
    if contract is None:
        return
    ledger=Ledger(contract,"frozen")
    for i,row in enumerate(rows):
        output=row.get("output")
        if not isinstance(output,dict):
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
        accepted=set(ledger.accept(binding,output,row["return_monotonic_seconds"],"frozen"))-before
        if accepted:
            model.setdefault("medium_events",[]).append(dict(block=block,method=method,
                key=block+"/"+method+"/"+str(i),seconds=row["return_monotonic_seconds"]-t,n=len(photos),
                answers={k:ledger.facts[k] for k in sorted(accepted)},
                views={k:contract.fields[k].view for k in sorted(accepted)}))


def refresh(prior,roots):
    model=read(prior)
    parents=model["artifacts"]
    parents[str(prior)]=digest(prior)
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
                model["medium"].append(dict(key=key,block=block,n=len(row["image_sha256"]),
                                       duration=seconds,ok=bool(row.get("output"))))
            task=next(c for c in reg["config"]["cases"] if c["id"]==case)["instruction"]
            record_observed(model,task,rows,anchor,block,method,history)
            if method=="flexed":
                events=registered(history/"flex.jsonl",lines)
                starts=[e["t"] for e in events if e["event"]=="defer-unsent"]
                # Use episode pass solely to gate prior task support. No
                # assessment data at all from the next run is accepted here.
                passed=registered(ep/"grade.json",read)["strict"]
                for t in starts:
                    receipt=next((r for r in rows if r["dispatched_monotonic_seconds"]>t),None)
                    seconds=None
                    if receipt is not None:
                        seconds=receipt["return_monotonic_seconds"]-receipt["dispatched_monotonic_seconds"]
                    deferred.append(dict(ok=bool(passed and seconds is not None),seconds=seconds))
    model["pair"].extend(deferred)
    model["update"]={"studies":[p.name for p in roots],"new_joint":len(deferred),
        "joint_completed":sum(row["ok"] for row in deferred),
        "policy":"Failed deferred delivery suspends the class. No diagnosis of a causal effect."}
    return model

if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("prior",type=Path)
    ap.add_argument("roots",nargs="+",type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    model=refresh(args.prior,args.roots)
    write(args.out,model)
    print("medium",len(model["medium"]),model["update"])
    print("median seconds", {k:round(median(v),3) for k,v in model["motions"].items()})
