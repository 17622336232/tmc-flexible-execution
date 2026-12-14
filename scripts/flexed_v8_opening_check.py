"""Opening task-stage measurements and prospective risk stresses.

Only dispatched service outcomes and their timestamps enter the stress
extension. This profile is never added to an ordinary scene evaluation.
"""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import median

from research.flexed_v8.frontier_batches import forecast,propose
from research.flexed_v8.packet_risk import validated,counts,stress
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,audit
from scripts.flexed_v8_mobile_prior import include_returned_packets
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_pressure_flights import records
from scripts.flexed_v8_prefix_choices import first
from scripts.flexed_v8_diagnostics import write

GROUPS=("row-dev16","row-pressure03","row-pressure04")
PATTERNS=((3,3),(1,2,3),(1,3,2),(2,2,2))


def extended(reference,n):
    """Sensitivity only. Use all earlier pressure jobs for transport, no fault priors."""
    h=deepcopy(reference)
    names=["row-pressure%02d"%i for i in range(1,n+1)]
    if any("row-pressure" in k for k in h["sources"]):
        raise ValueError("Separate the ordinary and stress populations")
    for ep,cfg in records(names):
        if ep.name in ("original","srdrone","typefly"):
            continue
        check=verified(ep)
        runs=lines(check("private/robot/model_calls.jsonl"))
        grants={r["call"]:r for r in lines(check("private/robot/scheduler.jsonl")) if r["event"]=="receipt"}
        seen=set()
        for i,q in enumerate(runs,1):
            x=q["input"]
            station=x["geometry"]["station"]
            if (not station.startswith("S") or x.get("pending_surveys") or x.get("pending_details")
                    or x.get("pending_recheck") or station in seen):
                continue
            seen.add(station)
            if q.get("error") or station not in grants[i]["accepted"]:
                raise ValueError("The pressure supplement contains an unsupported singleton")
            pic=x["current_image_id"]
            if exposures(check,q)[pic]["key"]!=station:
                raise ValueError("Different camera role")
            row,=[v for v in q["output"]["records"] if v["evidence_image_id"]==pic and
                    v["object_id"]==station and type(v["facts"].get("cracked")) is bool]
            # Actual completed outcome only, never the simulated condition.
            h["mobile"].append(dict(block=ep.parent.name+"/"+ep.name,n=len(q["image_sha256"]),
                    role="S",status="complete",outcome=row["facts"]["cracked"],
                    duration=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]))
        h["sources"][str(ep/"digests.json")]=digest(ep/"digests.json")
    return include_returned_packets(h,names)


def schedule(h,cfg,start):
    goals=start["goals"]
    # A public resource grid, not a time read from the world being scored.
    s=State(tuple(k for k in goals if k.startswith("S")),{},"S1",0.,708.,13,3,235.)
    opt=cfg["policy"]
    priced={}
    support=validated(h,opt["min_rows"])
    if not support:
        raise ValueError("Unusable calibration")
    samples=counts(support[1])
    for name,mode,changes in (
            ("old","flexed",{}),("symmetric","flexed",dict(symmetric_packets=True)),
            ("first","without-history",dict(earliest_group=True)),("fewest","without-history",{})):
        price=propose(s,Costs(goals,dict(h,leg_span=opt["leg_span"])),dict(opt,**changes),mode,True)
        priced[name]=dict(why=price["why"],response=price["selected"],
                shape=list(map(len,price["proof"].get("packets",()))),ms=1000*price["compute_s"],
                values=[{k:v[k] for k in ("widths","shared_s","risk_delta","gain_s")}
                        for v in price.get("estimates",())])
    return dict(issued=samples[0][1],lost=samples[0][2],
       choices=priced,stress={"".join(map(str,x)):stress(x,samples) for x in PATTERNS})


def position(ep,cfg):
    row=audit(ep,cfg)
    q=lines(ep/"private/robot/model_calls.jsonl")
    f=lines(ep/"private/flight/flight.jsonl")
    j=lines(ep/"private/robot/scheduler.jsonl")
    one=next(v for v in f if v["event"]=="camera_end" and v["key"]=="S1")
    grant=next(v for v in j if v["event"]=="work-update" and v["call"]==1)
    asked=next((v for v in j if v["event"]=="survey-choice"),{})
    history=Path(cfg["history"])
    if digest(history)!=read(ep.parent/"registration.json")["files"][str(history)]:
        raise ValueError("Forecast profile changed")
    pure=read(history)
    if any(str(ep.parent)+"/" in x for x in pure["sources"]):
        raise ValueError("Same-layout deployment history")
    prefix=first(ep,read(ep.parent/"registration.json"),pure)
    if (not prefix["supported"] or not grant["on_owed"] or not prefix["authorization"]
            or prefix["start_s"]!=one["t"]-f[0]["t"]):
        raise ValueError("Unmatched inspection grant")
    info=dict(group=ep.parent.name,arm=ep.name,elapsed_s=row["elapsed_s"],success=row["passed"],
         price_s=asked.get("value",{}).get("gain_s"),decision=prefix["decisions"]["flexed"],
         registered=digest(ep.parent/"registration.json"),source=digest(ep/"digests.json"))
    last=next((v for v in j if v["event"]=="receipt" and not any(k[0]=="S" for k in v["remaining"])),None)
    active=[r for r in q[1:] if r["input"]["geometry"]["station"].startswith("S")]
    pattern=[len(v["input"].get("pending_surveys",[])) or 1 for v in active]
    if sum(pattern)!=6:
        raise ValueError("Re-examined or unfinished exposure")
    info.update(widths=pattern)
    if not last:
        return dict(info,complete=False,error=(active[-1].get("error") or {})["code"])
    if (last["call"]!=1+len(active) or len(active)<2 or any(r.get("error") for r in active)):
        raise ValueError("Different front chronology")
    services=[r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"] for r in active]
    start=active[0]["dispatched_monotonic_seconds"]-one["t"]
    jobs,body,_=clock_data(ep)
    phases=defaultdict(list)
    for l,u,kind,key in body:
        if key.startswith("S") and u<=last["t"]:
            phases[kind,key].append(u-l)
    names=["S"+str(i) for i in range(1,7)]
    state=dict(info,complete=True,phase_s=last["t"]-one["t"],first_send_s=start,
               last_s=services[-1],services=services)
    if tuple(pattern) not in PATTERNS:
        return state
    if (any(len(phases["photo",k])!=2 for k in names)
            or any(len(phases["move",k])!=1 for k in names[1:])):
        raise ValueError("Cannot price an unobserved spare")
    legs=[phases["photo",k][0]+phases["move",k][0] for k in names[1:]]
    spares=[phases["photo",k][1] for k in names]
    ideal=forecast(pattern,legs,spares,lambda i,w:services[i])["seconds"]
    return dict(state,legs=legs,spares=spares,ideal_s=ideal,unexplained_s=state["phase_s"]-ideal)


def paired(prefix):
    """No speculative service splits. Include both directions of delivery."""
    out=[]
    for name in GROUPS:
        pool=[v for v in prefix if v["group"]==name and v["complete"] and "legs" in v]
        for early,late in product((v for v in pool if v["widths"]==[1,3,2]),
                                  (v for v in pool if v["widths"]==[3,3])):
            variants=[]
            for source in (early,late):
                for tariff in ("own","same-terminal","same-all-3.5","same-all-6","same-all-9"):
                    def elapsed(x):
                        def price(i,k):
                            if tariff=="same-terminal" and i+1==len(x["widths"]):
                                return source["last_s"]
                            return float(tariff.split("-")[-1]) if tariff.startswith("same-all") else x["services"][i]
                        return forecast(x["widths"],source["legs"],source["spares"],price)["seconds"]
                    variants.append(dict(body=source["arm"],clock=tariff,early=elapsed(early),
                                         late=elapsed(late),early_gain_s=elapsed(late)-elapsed(early)))
            out.append(dict(group=name,early=early["arm"],late=late["arm"],variants=variants,
                 observed_front_s=late["phase_s"]-early["phase_s"],
                 observed_total_s=late["elapsed_s"]-early["elapsed_s"] if early["success"] and late["success"] else None))
    return out


def compare():
    items=[]
    for group in GROUPS:
        root=BASE/group
        cfg=read(root/"registration.json")["config"]
        items.extend(position(root/name,cfg) for name in cfg["order"] if name not in ("original","typefly","srdrone"))
    beginning=lines(root/"flexed/private/flight/flight.jsonl")[0]
    h=read(cfg["history"])
    expiry={}
    for name,n in (("ordinary-only",0),("plus-pressure01-03",3),("plus-pressure01-04",4)):
        expiry[name]=schedule(extended(h,n) if n else h,cfg,beginning)
    return dict(positions=items,comparisons=paired(items),sensitivity=expiry,
         scope="Full dispatched front pairs, charges and interruptions retained. "
               "Separate timing sensitivities cannot regrade an online task. "
               "New price tests are only on a template state. No pressure frequency in an ordinary deployment.",
         script=digest(Path(__file__)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    data=compare()
    write(a.out,data)
    print(len(data["positions"]),len(data["comparisons"]))
    for group,row in data["sensitivity"].items():
        print(group,row["issued"],row["lost"],[(k,v["response"],v["shape"])
             for k,v in row["choices"].items()])
