"""Collect ordered receipt clocks and distinguish first and terminal exposure sets.

All article-level task results remain in the ordinary tables. A successful
cost trace is conditional on every required reply. Missing clocks and
interruptions remain visible and are not imputed as quick successes.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_terminal_fronts import ROOT,front,fixed,compare


def traces(ep,n,h):
    name=ep.parent.name
    def checked(name):
        f=ep/name
        if (h["sources"].get(str(f))!=digest(f) or
                digest(f)!=read(ep/"digests.json")[name]):
            raise ValueError("Different historical run")
        return f
    data=lines(checked("private/robot/model_calls.jsonl"))
    checked("private/flight/flight.jsonl")
    jobs,body,_=clock_data(ep)
    entry=tuple("S"+str(i+1) for i in range(n))
    def incomplete(reason):
        return dict(group=name,count=n,status=reason)
    if not data or data[0].get("error"):
        return incomplete("interrupted-start")
    if len(data)!=len(jobs):
        raise ValueError("Missing service clock")
    rows=data[1:n+1]
    if not rows:
        return incomplete("no-front")
    requests=[]
    active=[]
    for q in rows:
        stations=(q["input"].get("pending_surveys") or [])
        block=[s["station"] for s in stations] or [q["input"]["geometry"]["station"]]
        if not all(k.startswith("S") for k in block):
            break
        if (q["input"].get("pending_details") or q["input"].get("pending_recheck")
                or block!=list(entry[len(active):len(active)+len(block)])):
            return incomplete("other-exposures")
        active.extend(block)
        if q.get("error"):
            return incomplete("interrupted-front")
        if (len(q["image_sha256"])!=(len(block)+1 if stations else 2 if not requests else 3)):
            return incomplete("different-input")
        requests.append((len(block),q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]))
        if len(active)==n:
            break
    if tuple(active)!=entry:
        return incomplete("interleaved")
    sizes=[u[0] for u in requests]
    last=jobs[len(requests)]
    overlap=sum(max(0.,min(b,last[1])-max(a,last[0])) for a,b,_,site in body
                if site.startswith(("D","via-")))
    return dict(group=name,count=n,status="single" if len(requests)==n else
                "two-triples" if sizes==[3,3] else "other-partition",widths=sizes,
                duration=[q[1] for q in requests],credit=overlap)


def terminal():
    """Stronger paired same-photo sensitivity. No task evaluation images."""
    tail=read(ROOT/"summary.json")
    matched=list(fixed.verify_registration(read(ROOT/"registration.json"),ROOT))
    if len(matched)!=4 or len(tail)!=len(matched):
        raise ValueError("Incomplete receipts")
    for v,(name,q) in zip(tail,matched):
        if (q["model"]!="gpt-6.1-terra" or q["reasoning_effort"]!="medium" or v["pair"]!=name
                or v["elapsed"]!=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
                or (q.get("error") or {}).get("code")!=v["error"]):
            raise ValueError("Incorrect archived clock")
    prior=[compare(v) for v in read(front.ROOT/"summary.json") if v["sites"]==["S4","S5","S6"]]
    if len(prior)!=1:
        raise ValueError("Missing earlier material")
    for row in tail+prior:
        ep=BASE/row["pair"]/"flexed"
        jobs,body,_=clock_data(ep)
        spend=[sum(b-a for a,b,_,k in body if k==s and a>=jobs[4][0] and a<jobs[6][1])
               for s in ("S5","S6")]
        if abs(sum(spend)-row["physical"])>1e-6:
            raise ValueError("Cannot match physical suffix")
        strong=sum(max(t,z) for t,z in zip(row["single_calls"],spend+[0.]))-row["credit"]
        ok=row["charged_gain"] is not None
        yield dict(group=row["pair"],fresh=row in tail,strict=row["strict"],valid=row["valid"],
                   elapsed=row["elapsed"],observed=row["charged_gain"],
                   ideal=strong-row["prior_window"]+row["credit"]+row["charged_gain"] if ok else None,
                   strong_no_spares=strong-row["physical"]-.16-row["elapsed"] if ok else None,
                   timestamp_window=row["prior_window"],interruption=any(row["single_failed"]))


def followup_delays(h):
    """Pair each accepted terminal packet with its own execution continuation.

    No crop, world label or decoded identifier is used. The duration of an
    extra action-only call is never pasted onto another packet's service.
    Unmatched attempts remain unavailable for a transfer, including outages.
    """
    from scripts.flexed_v8_mobile_prior import settled_turn
    observations=[]
    seen=set()
    for tick in h.get("continuation_turns",()):
        if tick["role"]!="S" or tick["still_due"]!=1:
            continue
        name,arm=tick["block"].split("/")
        if arm=="original":
            continue
        if (not name.startswith("row-dev") or not name[7:].isdigit() or not arm
                or not arm.replace("-","").isalnum()):
            raise ValueError("Unrecognized development source")
        ep=BASE/name/arm
        seals=read(ep/"digests.json")
        def signed(part):
            f=ep/part
            if digest(f)!=seals[part] or h["sources"].get(str(f))!=seals[part]:
                raise ValueError("Unverified follow-up clock")
            return lines(f)
        calls=signed("private/robot/model_calls.jsonl")
        i=tick["call"]-1
        if (not 1<=i<len(calls) or (ep,i) in seen):
            raise ValueError("Unmatched or repeated service")
        seen.add((ep,i))
        prior,follow=calls[i-1:i+1]
        fields=prior["input"].get("pending_surveys",())
        if not fields:
            continue
        before,=[r for r in signed("private/robot/scheduler.jsonl")
                 if r["event"]=="receipt" and r["call"]==i]
        target,=before["remaining"]
        if not target.startswith("D") or target[1:]==prior["input"]["geometry"]["station"][1:]:
            continue
        if (not settled_turn(follow["input"],prior,before)
                or len(fields) not in (2,3) or set(before["accepted"])!={q["station"] for q in fields}
                or follow["logical_job_attempt"]!=i+1 or prior["logical_job_attempt"]!=i
                or not prior["return_monotonic_seconds"]<=before["t"]<=follow["dispatched_monotonic_seconds"]
                or abs(tick["duration"]-(follow["return_monotonic_seconds"]-follow["dispatched_monotonic_seconds"]))>1.e-7):
            raise ValueError("A follow-up used a different agreement or interval")
        service=prior["return_monotonic_seconds"]-prior["dispatched_monotonic_seconds"]
        key="adjacent_surveys" if len(fields)==2 else "triple_surveys"
        if not any(v.get("group")==name and v.get("binding") and v["ok"]
                   and v["duration"]==service for v in h[key]):
            raise ValueError("Unmatched packet")
        after=signed("private/flight/flight.jsonl")
        end=next((v for v in after if v["event"]=="move_start"
                  and v["t"]>=prior["dispatched_monotonic_seconds"]),None)
        action=(follow.get("output") or {}).get("action",{})
        agreed=(tick["status"]=="returned" and not follow.get("error")
                 and action.get("type")=="move" and action.get("goal")==target
                 and not follow["output"].get("records") and end is not None and end["key"]==target
                 and end["t"]>=follow["return_monotonic_seconds"])
        observations.append(dict(group=name,width=len(fields),service=service,
                 followup=tick["duration"],settled=agreed,
                 elapsed=end["t"]-prior["dispatched_monotonic_seconds"] if agreed else None))
    return observations


def terminal_roles(controls):
    """Only six fronts support an S1-S3 to S4-S6 return decision.

    Short rows still feed packet latency and reliability. Their terminal
    service clocks stay distinguishable from the six-bay return cohort.
    """
    packet=[]
    short=[]
    for r in controls:
        widths=r.get("widths")
        if not widths or widths[-1]!=3:
            continue
        n=r["count"]
        if (type(n) is not int or n not in (3,4,5,6) or sum(widths)!=n
                or any(type(w) is not int or w not in (1,2,3) for w in widths)
                or len(widths)!=len(r["duration"]) or
                any(type(d) not in (float,int) or not 0<d<float("inf") for d in r["duration"])):
            raise ValueError("Incorrect terminal clock role")
        entry=dict(group=r["group"],source="mobile",terminal=True,
                   duration=r["duration"][-1],ok=True)
        if n==6:
            packet.append(entry)
        else:
            short.append(dict(entry,count=n))
    return packet,short


def extend(source,through):
    h=read(source)
    checked={}
    controls=[]
    if "ordered_fronts" in h:
        raise ValueError("Duplicate profile")
    for i in range(6,through+1):
        folder=BASE/("row-dev%02d"%i)
        reg=folder/"registration.json"
        cfg=read(reg)["config"]
        if (cfg["id"]!=folder.name or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"
                or cfg["study"]!="development" or cfg.get("calibration_cracks") is not None):
            raise ValueError("Only ordinary historical development groups")
        checked[str(reg)]=digest(reg)
        for k in cfg["order"]:
            if k in ("original","common","typefly","srdrone"):
                continue
            ep=folder/k
            if read(ep/"start.json")["registration"]!=digest(reg):
                raise ValueError("Unverified historical source")
            controls.append(traces(ep,cfg["count"],h))
    # All flagged labels here are historical calibration aggregates only.
    # The current scene, verdicts or current request clocks cannot enter.
    terminals=list(terminal())
    packet,short=terminal_roles(controls)
    for v in terminals:
        packet.append(dict(group=v["group"],source="fixed",terminal=True,
                           duration=v["elapsed"],ok=v["strict"]))
    for row in packet+short:
        if row["source"]=="mobile" and not any(r.get("group")==row["group"] and r.get("binding")
                and r.get("ok") and r["duration"]==row["duration"] for r in h["triple_surveys"]):
            raise ValueError("Unconfirmed terminal triple")
    # A triple used mid-survey must not become a terminal duration.
    # Incomplete packets still enter the original quality/risk veto.
    if not all(r.get("ok") for r in h["triple_surveys"]):
        recorded=[r for r in h["triple_surveys"] if not r.get("ok")]
        h["unsettled_triples"]=len(recorded)
    for p in (source,ROOT/"registration.json",ROOT/"summary.json",front.ROOT/"summary.json",*ROOT.glob("*/digests.json")):
        checked[str(p)]=digest(p)
    h["sources"].update(checked)
    h["ordered_fronts"]=controls
    h["terminal_triples"]=packet
    if short:
        h["short_terminal_triples"]=short
    return h,terminals


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    a=p.parse_args()
    h,tail=extend(a.prior,a.through)
    write(a.out,h)
    counts=Counter(v["status"] for v in h["ordered_fronts"])
    write(a.audit,dict(cells=tail,counts=counts,source=digest(a.prior),code=digest(Path(__file__))))
    print(counts)
    for yes in (True,False):
        rows=[v for v in tail if v["ideal"] is not None and (v["fresh"] or not yes)]
        print(len(rows),mean(v["observed"] for v in rows),mean(v["ideal"] for v in rows))
