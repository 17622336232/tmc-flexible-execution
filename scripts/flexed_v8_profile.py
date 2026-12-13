"""Freeze only pre-decision statistics, not task answers or evaluation labels."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from research.flexed_v8.history import digest,stats
from research.flexed_v8.referee import read,lines,where
from research.flexed_v8.evidence import view_of_image
from scripts.flexed_v8_diagnostics import write

ROOT=Path("outputs/flexed-v8")
CAL=ROOT/"medium-calibration-01"


def profile():
    inputs={}
    def source(path):
        inputs[str(path)]=digest(path)
        return read(path)
    audit=source(ROOT/"mechanism-01/index.json")
    old=[r for r in audit["requests"] if r["phase"]=="native" and r["family"]=="room"
         and r["model"]=="gpt-6.1-terra" and r["effort"]=="max" and r["clock"]=="dispatch-return"]
    movement=[r for r in audit["clocks"] if r["family"]=="room" and r["action"] in ("move","pending-photo")]
    pooled=defaultdict(list)
    for q in old:
        pooled[str(q["n_image"])].append(q)
    # Sample unit is a completed attempt, not each time the old planner polled.
    service={n:dict(seconds=stats(q["seconds"] for q in samples if q["status"]=="complete"),
                    failures=dict(Counter(q["status"] for q in samples if q["status"]!="complete")))
             for n,samples in pooled.items()}
    motions=defaultdict(list)
    captures=[]
    for ep in sorted((CAL/"smoke-2").glob("*/original"))+sorted(CAL.glob("*/original")):
        start=source(ep/"result.json")["anchor"]
        route=ep/"private/robot/physical.jsonl"
        inputs[str(route)]=digest(route)
        rows=lines(route)
        for row in rows:
            elapsed=row["end"]-row["start"]
            if not row["ok"]:
                continue
            if row["kind"]=="photo":
                captures.append(elapsed)
                continue
            a,b=(where(row[k],start) for k in ("before","after"))
            if a!=b and a and b:
                motions[a+b].append(elapsed)
    medium=[]
    for path in sorted(CAL.glob("*/original/private/robot/model_calls.jsonl")):
        inputs[str(path)]=digest(path)
        for i,j in enumerate(lines(path)):
            assert j["model"]=="gpt-6.1-terra" and j["reasoning_effort"]=="medium"
            medium.append(dict(key=path.parts[-5]+str(i),block=path.parts[-5],n=len(j["image_sha256"]),
                               duration=j["return_monotonic_seconds"]-j["dispatched_monotonic_seconds"],
                               ok=bool(j.get("output"))))
    paired=source(ROOT/"medium-pair-01/summary.json")
    prior=[]
    seen=set()
    for q in sorted(old,key=lambda r:r["terminal_at"]):
        if q["status"]!="complete":
            continue
        request=Path(q["file"])
        if not request.exists() or digest(request)!=audit["manifest"][str(request)]:
            raise ValueError("Changed historical evidence")
        entry=lines(request)[q["row"]-1]
        answer=entry.get("output") or {}
        params=entry["input"]
        if not params.get("view_history"):
            continue
        visible={}
        views={}
        for r in answer.get("records",[]) or []:
            flag=(r.get("facts") or {}).get("visible")
            if isinstance(r.get("object_id"),str) and type(flag) is bool:
                name=r["object_id"]
                view=view_of_image(params,r.get("evidence_image_id"),params["view_history"][0]["yaw"])
                unit=q["file"],name,view
                if not view or unit in seen:
                    continue
                seen.add(unit)
                visible[name]=flag
                views[name]=view
        if visible:
            prior.append(dict(block=q["block"],key=q["key"][:16],seconds=q["seconds"],
                              answers=visible,views=views,n=q["n_image"]))
    return dict(artifacts=inputs,medium=medium,pair=[dict(seconds=row.get("service"),ok=row["strict"]) for row in paired],
                latest_events=prior,legacy=service,legacy_status=dict(Counter(q["status"] for q in old)),
                motions=dict(motions),captures=captures,archival_motion=dict(
                    successes=stats(r["seconds"] for r in movement if r["ok"] and r["action"]=="move"),
                    count=len(movement),fail=sum(not r["ok"] for r in movement)),
                scope="Public indoor camera only. Returned bits and clock samples never authorize an action or supply a report.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    model=profile()
    write(a.out,model)
    print({k:v for k,v in model.items() if k in ("medium","pair","legacy_status","archival_motion")})
    print("Historical gate sample units",len(model["latest_events"]))
