"""Offline fixed-photo examiner. The controller never imports this file."""
from collections import Counter
from pathlib import Path

from research.flexed_v8.inspection_referee import expected
from scripts.flexed_v8_split_calibration import checked,REGISTRATION
from scripts.flexed_v8_split_trial import (
    source,BASE,ROOT,read,digest,write,lines)
from scripts.flexed_v8_split_resume import position,verify
from scripts.flexed_v8_sensor_report import parse
from scripts.flexed_v8_cohort_report import save_table

RESULT=ROOT/"quality.json"


def examine(job,row):
    n=job["block"]
    cfg,s,original=source(n)
    ep=BASE/cfg["id"]/"srdrone"
    hashes=read(ep/"digests.json")
    for f in ("simulation/private/truth.json","masks.json"):
        if digest(ep/f)!=hashes[f]:
            raise ValueError("Evaluation archive changed")
    truth=expected(cfg,read(ep/"simulation/private/truth.json")["devices"])
    masks=read(ep/"masks.json")
    values,status=parse(job,row.get("output") or {},s)
    if row.get("error"):
        values,status={},row["error"].get("code","failed")
    correct=valid=0
    if job["items"]!=[e for e in original if e in job["items"]]:
        raise ValueError("Different copies")
    for item in job["items"]:
        q=item["question"]
        name=q["view"]
        meta=masks[q["image_id"]]
        if meta["site"]!=name or meta["sha256"]!=item["digest"] or name not in truth:
            raise ValueError("Unbound exposure in independent check")
        valid+=int(meta["valid"] is True)
        v=values.get(name)
        correct+=int(meta["valid"] is True and type(v) is type(truth[name]) and v==truth[name])
    duration=row["return_monotonic_seconds"]-row["dispatched_monotonic_seconds"]
    write_s=row.get("connection_phase_seconds",{}).get("submitted")
    clock_ok=type(write_s) in (int,float) and 0.<=write_s<duration<=45.
    return dict(position=n,field=s.first,part=job["part"],width=job["width"],bound=valid,
                parsed=len(values),correct=correct,status=status,clock=clock_ok,
                seconds=round(duration,6),write=round(write_s,6) if clock_ok else "")


def evaluate():
    support=checked()
    q,_,count=verify()
    results=[]
    for j,job in enumerate(q["jobs"]):
        row,=lines(position(j)/"model_calls.jsonl")
        results.append(dict(number=j+1,**examine(job,row)))
    cohorts={}
    for f in ("blocked","cracked"):
        entries=[r for r in results if r["field"]==f]
        labels=[v for v in support["split_history"] if v["field"]==f]
        counts=Counter(x["position"] for x in entries)
        if len(counts)!=4 or set(counts.values())!={6} or len(labels)!=4 or sum(x["width"] for x in entries)!=44:
            raise ValueError("Incorrect number of independent groups")
        ok=all(v["clock"] and v["width"]==v["correct"]==v["bound"]==v["parsed"]
                    and v["status"]=="complete" for v in entries) and all(v["agree"] for v in labels)
        cohorts[f]=dict(eligible=ok,blocks=len(counts),services=len(entries),
                        valid=sum(v["bound"] for v in entries),measured=sum(v["parsed"] for v in entries),
                        correct=sum(v["correct"] for v in entries),agreement=sum(v["agree"] for v in labels))
    return dict(registration=REGISTRATION,spent=count,history=digest(ROOT/"observed.json"),
                quality=cohorts,receipts=support["receipts"]),results


if __name__=="__main__":
    from csv import DictReader
    out,data=evaluate()
    target=ROOT/"accuracy.csv"
    if not target.exists():
        save_table(target,data)
    if list(DictReader(target.read_text().splitlines()))!=[{k:str(v) for k,v in item.items()} for item in data]:
        raise ValueError("Different calibration result")
    out["evaluation"]=digest(target)
    if not RESULT.exists():
        write(RESULT,out)
    if read(RESULT)!=out:
        raise ValueError("Closed result differs")
    print(out["spent"],out["quality"],digest(RESULT))
