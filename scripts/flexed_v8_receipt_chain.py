"""Independent post-run chain from *admitted* returns to the final report.

The historical grader is immutable. It may cite an earlier matching raw
statement on a source that the controller only accepted in a later call.
That earlier raw statement cannot explain a successful scheduling decision.
"""
from collections import defaultdict
import json
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import clock_data
from scripts.flexed_v8_row import public_controls as controls


def admitted(folder,cfg):
    source=folder/"private/robot"
    inp=lines(source/"model_calls.jsonl")
    returns={e["call"]:e for e in lines(source/"scheduler.jsonl") if e["event"]=="receipt"}
    grade=read(folder/"grade.json")
    final=read(folder/"result.json")
    _,actions,_=clock_data(folder)
    end=min((a for a,b,kind,k in actions if kind=="move" and k.startswith(("H","home-leg-"))),
            default=final["started"]+final["elapsed"])
    known=defaultdict(list)
    accepted={}
    contract=controls(cfg)["inspection"]
    sites=tuple("S%d"%i for i in range(1,cfg["count"]+1))
    ok=not bool(any(r.get("conflict") or r.get("violations") for r in returns.values()))
    for i,c in enumerate(inp,1):
        event=returns.get(i,{})
        answer=c.get("output") or {}
        source_ids=shown_ids(c["input"])
        for key in set(event.get("accepted",())):
            candidates=[]
            # Ordinary control can repeat a correctly sourced fact inside
            # its submission. A dedicated camera can only return records.
            reply_rows=list(answer.get("records") or [])
            if not c["input"].get("question_photos") and isinstance(answer.get("report"),dict):
                reply_rows.extend(answer["report"].get("records") or [])
            for row in reply_rows:
                if not isinstance(row,dict) or row.get("object_id")!=key:
                    continue
                field=contract.fields(row,sites)
                pic=row.get("evidence_image_id")
                if (len(field)!=1 or field[0][0]!=key or not isinstance(pic,str)
                        or pic not in source_ids or pic not in event["source_ids"]):
                    continue
                meta=read(source/(pic+".json"))
                if (meta["key"]!=key or meta["sha256"]!=c["image_sha256"][source_ids.index(pic)] or
                        meta["received"]>c["dispatched_monotonic_seconds"]):
                    raise ValueError("Recorded source mismatch")
                candidates.append((pic,row["facts"]))
            if len({json.dumps(v,sort_keys=True) for v in candidates})!=1:
                ok=False
                continue
            pic,value=candidates[0]
            known[key].append((event["t"],i,pic,value))
    changed=missing=0
    rows=(final.get("report") or {}).get("records") or []
    for site,item in grade["evidence"].items():
        # Require the actual submitted row, including all nested fact types.
        same=[r for r in rows if r.get("object_id")==site and r.get("evidence_image_id")==item["source"]]
        candidates=[i for t,i,p,v in known[site] if p==item["source"] and t<=end and
                    any(json.dumps(v,sort_keys=True)==json.dumps(r.get("facts"),sort_keys=True) for r in same)]
        if not candidates:
            missing+=1
            continue
        accepted[site]=min(candidates)
        changed+=int(item["call"]!=accepted[site])
    violations=0
    # Two fully accessible instruments have no collection/reading barrier.
    # All other detail reads must follow the actual release, not an earlier
    # rejected remark. A pending precollect may authorize motion only.
    if not getattr(contract,"pair_sources",False):
        checks=[(k,a,kind) for a,b,kind,k in actions if k.startswith("D")]
        for job in inp:
            for pic in shown_ids(job["input"]):
                k=read(source/(pic+".json"))["key"]
                if k.startswith("D"):
                    checks.append((k,job["dispatched_monotonic_seconds"],"read"))
        for k,t,kind in checks:
            primary="S"+k[1:]
            if kind!="read" and getattr(contract,"precollect",False):
                # Arrival and firing both need real prior photographs. No
                # new capture may start after a disqualifying measurement.
                if (not any(b<=t and op=="photo" and j==primary for a,b,op,j in actions)
                        or any(s<=t and not contract.matches(v[contract.first])
                               for s,i,pic,v in known[primary])):
                    violations+=1
                continue
            measured={j:v[contract.first] for j in sites for s,_,pic,v in known[j] if s<=t}
            if primary not in contract.released(sites,measured):
                violations+=1
    return accepted,dict(rebound_readings=changed,unmatched_reports=missing,activation_errors=violations,
                         receipt_chain=not (missing or violations) and ok)
