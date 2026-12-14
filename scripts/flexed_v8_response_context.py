"""Build a chronological return-action history from issued observations only.

No world or evaluation files. Conditions are defined before dispatch, the
label is obtained after the response. Count aborted requests as well.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from research.flexed_v8.pending_survey import expectation
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_report import check_attempts


def samples(ep):
    if not (ep/"digests.json").is_file():
        raise ValueError("Use only sealed episodes")
    seal=read(ep/"digests.json")
    f=ep/"private/robot"
    def checked(p):
        if digest(p)!=seal[str(p.relative_to(ep))]:
            raise ValueError("Unconfirmed input")
        return p
    calls=lines(checked(f/"model_calls.jsonl"))
    journal=f/"scheduler.jsonl"
    if not journal.exists() and len(calls)==1 and calls[0].get("error"):
        return []
    if not calls:
        return []
    log=lines(checked(journal))
    receipts={v["call"]:v for v in log if v["event"]=="receipt"}
    updates={v["call"]:v for v in log if v["event"]=="work-update"}
    seen=set()
    earlier=set()
    rows=[]
    for i,req in enumerate(calls,1):
        before=receipts.get(i-1,{})
        question=req["input"]
        station=question.get("geometry",{}).get("station")
        owes=set(before.get("remaining",()))
        fronts=sorted(k for k in owes if k.startswith("S"))
        details=[k for k in owes if k.startswith("D")]
        scope=before.get("offer",())
        eligible=(scope and details and fronts==[station] and station==scope[-1] and station not in seen
                  and not question.get("pending_surveys") and not question.get("pending_recheck")
                  and not question.get("pending_details") and not before.get("violations")
                  and not before.get("conflict"))
        if eligible:
            if not set(details)<=earlier:
                raise ValueError("Unobserved detail")
            target=next("D"+s[1:] for s in reversed(scope) if "D"+s[1:] in details)
            name=question["current_image_id"]
            meta=read(checked(f/(name+".json")))
            if (meta["key"]!=station or meta["received"]>req["dispatched_monotonic_seconds"]
                    or digest(checked(f/(name+".jpg")))!=meta["sha256"]
                    or meta["sha256"]!=req["image_sha256"][-1]
                    or before["t"]>req["dispatched_monotonic_seconds"]):
                raise ValueError("Not available at the proposed decision")
            after=receipts.get(i,{})
            response=req.get("output") or {}
            grounded=station in after.get("accepted",[])
            negative=grounded and any(row.get("object_id")==station
                  and row.get("evidence_image_id")==name and (row.get("facts") or {}).get("cracked") is False
                  for row in (response.get("records") or []))
            old=updates.get(i-1,{})
            fresh=updates.get(i,{})
            same=all(old.get(k)==fresh.get(k) for k in ("scope","local","finish","on_owed"))
            action=response.get("action") or {}
            agreed=(action.get("type")=="move" and action.get("goal")==target and not response.get("report"))
            error=(req.get("error") or {}).get("code")
            if error not in (None,"network_error","timeout"):
                raise ValueError("Unsettled historical action")
            verdict=error or ("use" if (negative and same and agreed and not after.get("conflict")
                          and not after.get("violations") and target in after.get("remaining",())) else "restore")
            rows.append(dict(group=ep.parent.name,count=len(scope),known_positive=len(earlier),
                         outstanding=len(details),n=len(req["image_sha256"]),response=verdict,
                         duration=req["return_monotonic_seconds"]-req["dispatched_monotonic_seconds"]))
        if station:
            seen.add(station)
        answer=receipts.get(i,{})
        # Reconstruct positives only from previously accepted attached rows.
        for row in ((req.get("output") or {}).get("records") or []):
            k=row.get("object_id")
            if (k in answer.get("accepted",()) and (row.get("facts") or {}).get("cracked") is True
                    and row.get("evidence_image_id") in answer.get("source_ids",())):
                earlier.add("D"+k[1:])
    return rows


def augment(base,groups):
    profile=read(base)
    if profile.get("final_survey_returns") or list(groups)!=sorted(set(groups)):
        raise ValueError("Chronological history only")
    additions=[]
    profile["sources"][str(base)]=digest(base)
    for group in groups:
        reg=BASE/group/"registration.json"
        cfg=read(reg)["config"]
        if (not group.startswith("row-dev") or cfg.get("calibration_cracks") is not None
                or cfg["id"]!=group or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"):
            raise ValueError("Not ordinary development data")
        for k in cfg["order"]:
            ep=BASE/group/k
            if not ep.exists() or k in ("original","srdrone","typefly"):
                continue
            if (not (ep/"digests.json").is_file() or
                    read(ep/"start.json")["registration"]!=digest(reg)):
                raise ValueError("Unsealed source")
            robot=ep/"private/robot"
            calls=lines(robot/"model_calls.jsonl")
            if calls:
                check_attempts(lines(robot/"sends.jsonl"),calls,cfg["per_arm"])
            for f in (robot/"model_calls.jsonl",robot/"scheduler.jsonl"):
                if f.is_file():
                    name=str(f)
                    if name not in profile["sources"] or profile["sources"][name]!=digest(f):
                        raise ValueError("Mixed generation of priors")
            additions.extend(samples(ep))
    profile["final_survey_returns"]=additions
    profile["scope"]+=" Includes conditional response class at the last outstanding single front. No current truth or future elapsed time."
    return profile


def rolling(rows):
    stream=[]
    for i,r in enumerate(rows):
        past=[q for q in rows if q["group"]<r["group"]]
        tag={k:r[k] for k in ("count","known_positive","outstanding","n")}
        trials=[]
        # Cost stress values, not measured motion for the unobserved route.
        for pre,post in ((3.,3.),(4.5,4.5),(4.5,9.)):
            comparisons={}
            for idea in ("conditional","marginal"):
                v=expectation(tag,past,0.,pre,post,.04,4,marginal=idea=="marginal")
                comparisons[idea]=v.get("gain_s",0.)>.25 and v["reason"]=="matched"
            comparisons.update(prefetch=True,wait=False)
            cost=0. if r["response"] in ("timeout","network_error") else (
                min(pre,max(0.,r["duration"]-.04))-.04 if r["response"]=="use" else -pre-post-.04)
            trials.append(dict(first=pre,reverse=post,decision=comparisons,
                              if_selected_s=cost))
        stream.append(dict(i=i,group=r["group"],trials=trials))
    aggregates=[]
    for j in range(3):
        sizes=defaultdict(list)
        for event in stream:
            sizes[event["group"]].append(event["trials"][j])
        for name in ("wait","prefetch","conditional","marginal"):
            sums=[sum(x["if_selected_s"] if x["decision"][name] else 0. for x in v)/len(v) for v in sizes.values()]
            aggregates.append(dict(scenario=j,method=name,groups=len(sums),
                         changed=sum(e["trials"][j]["decision"][name] for e in stream),
                         mean_gain_s=sum(sums)/len(sums) if sums else None))
    return dict(stream=stream,summary=aggregates,
        scope="Matched cost sensitivity for recorded replies. Training uses earlier layouts only. No synthetic face value, physical adoption or online efficacy inferred.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("groups",nargs="+")
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--diagnostic",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or a.diagnostic.exists():
        p.error("Existing archive")
    h=augment(a.base,a.groups)
    write(a.out,h)
    obs=h["final_survey_returns"]
    table=rolling(obs)
    write(a.diagnostic,dict(table,profile=digest(a.out),program=digest(Path(__file__))))
    print(Counter((x["count"],x["known_positive"],x["outstanding"],x["response"]) for x in obs))
    print([(v["scenario"],v["method"],v["changed"],round(v["mean_gain_s"],3)) for v in table["summary"]])
