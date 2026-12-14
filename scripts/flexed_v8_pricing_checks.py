"""Independent directional timing and matched-tape diagnostics for V8.

No controller sees the measurement panel. One visit per equipment site.
Keep all elapsed choices and changed paths, never synthesize service output.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from math import isfinite
from pathlib import Path
from statistics import mean

from research.flexed_v8 import many_released as policy,service_band
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_approach_check import cut
from scripts.flexed_v8_prefix_clock import branch
from scripts.flexed_v8_direction_panel import recorded,patterns,ROOT
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit


def load(folder):
    record=read(folder/"registration.json")
    final=read(folder/"summary.json")
    if (final["registration"]!=digest(folder/"registration.json") or record["tours"]!=patterns()
            or sorted(final["rows"])!=sorted(patterns()) or folder!=ROOT):
        raise ValueError("Unfinished panel")
    edges={}
    for arm,row in final["rows"].items():
        if row!=read(folder/arm/"directions.json") or recorded(arm,record)!=row:
            raise ValueError("Unsealed measurement")
        for observed in row["rows"]:
            key=observed["origin"],observed["target"]
            if key in edges or not 0<observed["elapsed"]<200:
                raise ValueError("Bad directional effort")
            edges[key]=observed
    return record,edges


def seconds(seq,edges,photo,reply,parallel):
    """Static successful three-read sensitivity from S6, including home.

    Only an inspected and actually direct leg between two readings may
    overlap. No change of camera actuation times. No privileged claims
    about a trajectory through a different map or a new GPT response.
    """
    if (len(seq)!=3 or len(set(seq))!=3 or
            not all(isfinite(t) and t>0 for t in (photo,reply))):
        raise ValueError("Bad arrival, camera or service assumptions")
    value=edges["S6",seq[0]]["elapsed"]+photo
    for a,b in zip(seq,seq[1:]):
        entry=edges[a,b]
        leg=entry["elapsed"]+photo
        direct=entry["planned"]==entry["actual"]=="direct"
        value+=max(leg,reply) if direct and parallel else leg+reply
    return value+reply+edges[seq[-1],"H"]["elapsed"]


def evaluate(row,edges,photo,service,parallel,best_tail,*,alternate=False,admit=False):
    sites=tuple(row["released"])
    required=set(permutations(sites,2))|{("S6",s) for s in sites}|{(s,"H") for s in sites}
    missing=sorted(required-set(edges))
    if missing:
        return dict(complete=False,missing=missing)
    plans={s:tuple(t for t in permutations(sites) if t[0]==s) for s in sites}
    choices={}
    for initial in sites:
        if best_tail and alternate:
            raise ValueError("Two different suffix controls")
        legal=plans[initial] if best_tail else (plans[initial][-1:] if alternate else plans[initial][:1])
        values=[(seconds(plan,edges,photo,service,parallel),plan) for plan in legal]
        cost,seq=min(values)
        choices[initial]=dict(cost=cost,seq=list(seq))
    floor=min(r["cost"] for r in choices.values())
    resolved={}
    for k in ("suggestion","old","updated","nearest"):
        proposed=row[k]
        entry=edges["S6",proposed]
        actual=(entry["planned"]==entry["actual"]=="direct")
        resolved[k]=row["suggestion"] if admit and not actual else proposed
    totals={k:choices[v]["cost"] for k,v in resolved.items()}
    return dict(complete=True,best=floor,choices=choices,resolved=resolved,seconds=totals,
                regret={k:t-floor for k,t in totals.items()})


def aggregate(data):
    result={}
    for name in ("old","nearest","suggestion"):
        diffs=[p["seconds"][name]-p["seconds"]["updated"] for p in data if p["complete"]]
        if not diffs:
            result[name]=dict(used=0)
            continue
        result[name]=dict(used=len(diffs),win=sum(d>1e-6 for d in diffs),loss=sum(d< -1e-6 for d in diffs),
                          equal=sum(abs(d)<=1e-6 for d in diffs),mean=mean(diffs),low=min(diffs),high=max(diffs))
    return result


def panel():
    record,edges=load(ROOT)
    plan=record["choices"]
    if (len(plan)!=60 or len({(tuple(c["released"]),c["suggestion"]) for c in plan})!=60
            or any(r["nearest"]!=r["released"][0] or sorted(r["released"],reverse=True)!=r["released"] for r in plan)):
        raise ValueError("Not the preregistered decision grid")
    result=[]
    for t in record["services"]:
        for parallel in (False,True):
            for optimal in (False,True):
                cells=[evaluate(r,edges,record["photos"],t,parallel,optimal) for r in plan]
                result.append(dict(service=t,direct=parallel,optimal=optimal,summary=aggregate(cells),cases=cells))
    # Separate post-review sensitivity. Keep the full predeclared
    # results, including proposals the real gate would have declined.
    extra=[]
    for t in record["services"]:
        for parallel in (False,True):
            for follow in ("descending","alternate","optimal"):
                cells=[evaluate(r,edges,record["photos"],t,parallel,follow=="optimal",
                          alternate=follow=="alternate",admit=True) for r in plan]
                extra.append(dict(service=t,direct=parallel,tail=follow,summary=aggregate(cells),cases=cells))
    return dict(program=digest(Path(__file__)),panel=digest(ROOT/"summary.json"),
              choices=plan,edges=len(edges),scenarios=result,scope=record["scope"],
              post_review=extra,post_review_scope="A proposed change requires an actual direct "
              "S6 arrival and the matching direct probe, for every policy. Second suffix is the "
              "opposite order, not an observed GPT outcome. The two placements are sensitivities.")


def review(label):
    root=BASE/label
    reg=read(root/"registration.json")
    rows=[]
    for arm in reg["config"]["order"]:
        if arm not in ("flexed","without-history","fixed-separate","without-approach","prior-pricing"):
            continue
        ep=root/arm
        raw=audit(ep,reg["config"])
        cell=dict(arm=arm,seal=digest(ep/"digests.json"),passed=raw["passed"])
        rows.append(cell)
        if not raw["passed"]:
            cell.update(abort=raw["errors"])
            continue
        # Unsupported paths remain in the record. At a changed question
        # the response is not used. No current task time goes into a quote.
        tries=[]
        for enabled in (False,True):
            v=branch(ep,"flexed",settings=dict(measured_approach=True,service_envelope=enabled,
                            three_service=enabled and bool(reg["config"]["policy"].get("three_service"))))
            tries.append(dict(use_band=enabled,**v))
        cell["tries"]=tries
        from research.flexed_v8.referee import lines
        log=lines(ep/"private/robot/scheduler.jsonl")
        if not any(r["event"]=="released-order" and r.get("expanded") for r in log):
            cell.update(reason="no-multi-release")
            continue
        state,suggest,goals,h,opt,live=cut(ep)
        if digest(Path(reg["config"]["history"]))!=reg["files"][reg["config"]["history"]]:
            raise ValueError("History not registered")
        old,new=[policy.choose(state,suggest,goals,h,dict(opt,service_envelope=b,
                  three_service=b and bool(opt.get("three_service")),measured_approach=True),"flexed")
                  for b in (False,True)]
        if (old.get("proof")!=new.get("proof") or "old_extreme_s" in new.get("price",{})
                and abs(old["price"]["gain_s"]-new["price"]["old_extreme_s"])>1e-6):
            raise ValueError("Old stress or feasible set changed")
        cell.update(suggest=suggest,recorded=live["selected"],old=old,updated=new)
        nxt=policy.available(state)
        if len(nxt)==3 and suggest!=new["selected"] and new.get("price",{}).get("service_envelope"):
            alternative=(nxt[0],nxt[2],nxt[1])
            cell["alternate_continuation"]=policy.estimate(state,suggest,alternative,h,goals,
                          dict(opt,service_envelope=True,measured_approach=True))
    return dict(program=digest(Path(__file__)),pricing=digest(Path(service_band.__file__)),
                route=digest(Path(policy.__file__)),group=label,rows=rows,
                scope="Logged action, unchanged prefix and supported full executions. No new results.")


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--group")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    data=review(a.group) if a.group else panel()
    write(a.out,data)
    if a.group:
        for row in data["rows"]:
            print(row["arm"],row.get("recorded"),[(v["supported"],v["calls"]) for v in row.get("tries",())])
    else:
        for x in data["scenarios"]:
            print(x["service"],x["direct"],x["optimal"],x["summary"])
