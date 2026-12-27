"""Use an observed map capability to reprice two already-authorized readings.

A synchronous camera is enabled only for supported detail roles in the
shared contract. No new image, planning or camera request is issued.
The unavailable, mutable and transit cases have the same service tapes.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean
import json

from research.flexed_v8.paired_support import diagnostics,supported
from research.flexed_v8.scalar_history import calibration
from research.flexed_v8.scalar_read import shape
from scripts.flexed_v8_live_slots import (snapshots,sources,augmented,mission,PHASES,DUOS,
                                         controls,study,Camera,read)
from scripts.flexed_v8_field_protocol import SUBMISSIONS,SUB_HASH
from scripts.flexed_v8_split_calibration import FROZEN
from scripts.flexed_v8_waypoint_trial import shares,verified,Routes,ENABLE
from scripts.flexed_v8_design_support import design,save,digest
from scripts.flexed_v8_slot_benchmark import lines

WAREHOUSE=(81,83,87)
ARMS=("nominal","map","mutable","intermediate","full")


def cameras():
    if digest(SUBMISSIONS)!=SUB_HASH:
        raise ValueError("Changes to detail sensor history")
    return read(SUBMISSIONS)


def capabilities(bank):
    for k,b in (("previous",bank),("fixed",read(FROZEN)["scalar_bank"])):
        for d in diagnostics(b,4):
            del d["shape"]
            yield dict(study=k,**d)


def source(n,early,clocks,bank):
    cfg,h,offer,clock=sources(n,early,clocks)
    spec=controls(cfg)["inspection"]
    name=shape(spec,spec.second)
    if name not in supported(bank,4):
        raise ValueError("No approved pair measurement for this instrument")
    flags=dict(scalar_camera=True,scalar_shapes=(name,),measured_details=True)
    history=calibration(h,bank,spec,flags)
    if (h["stage_series"]!=history["stage_series"] or len(history["detail_pairs"])!=4
            or any(v["field"]!=spec.second for v in history["detail_pairs"])):
        raise ValueError("Do not change the first camera")
    return (cfg,dict(h,scalar_bank=bank),offer,clock),flags


def paired(params,boundary,arm,mask,phase,*,held=False):
    src,base=params
    route=Routes(src[-1],src[0]["transfer"]["scene"],boundary)
    f=dict(base,check_pair_window=arm in ("map","mutable","full"),staged_quotes=True)
    if arm in ("intermediate","full"):
        f.update(ENABLE)
    def prepare(stack,robot):
        # Only this immutable virtual graph has this extra invariant.
        if arm!="mutable":
            robot.flight.platform.fixed_until_movement=True
    trail={}
    def report(body,cam,answer,log,audit):
        quotes=[r for r in log if r.get("stage")=="detail-grouping"]
        if len(quotes)>1:
            raise ValueError("Repeated proposal")
        quote=next(iter(quotes),{})
        readings=[v for j,v in cam.sent.items()]
        if (route.open or sum(len(v["question_photos"]) for v in readings)!=audit["secondary"]
                or not all(v["view"].startswith("D") for msg in readings for v in msg["question_photos"])):
            raise ValueError("An unsupported role or incomplete stop")
        if quote.get("changed") and (not quote["proof"]["ok"] or not quote["reference"]["ok"]):
            raise ValueError("Uncertified service change")
        trail.update(reason2=quote.get("overlap_reason","no-pair"),
                selected2=quote.get("selected"),joined=quote.get("changed",False),
                paired_calls=len(readings),legs_split=len(route.completed),pair=quote.get("sites",()),
                claim=quote.get("scores",{}).get("together",{}).get("gain_s"))
    v=mission(*src,mask,phase,flags=f,impose=held,route_calendar=route,setup_control=prepare,inspect=report)
    return dict(arm=arm,external_primary_control=held,**trail,**v)


def run(bank,boundary):
    clocks=augmented()
    early=next(iter(snapshots()))[1]
    population=design()
    for n in WAREHOUSE:
        params=source(n,early,clocks,bank)
        for i,(mask,phase) in enumerate(product(sorted(set(population[n])),PHASES)):
            # Run both variants for *all* states. Add the two diagnostic
            # settings and mutable-map negative control for all possible D4-D1 suffixes.
            arms=ARMS if mask[0]==mask[3]=="1" else ("intermediate","full")
            for j in range(len(arms)):
                arm=arms[(i+j)%len(arms)]
                yield dict(task=n,**paired(params,boundary,arm,mask,phase))
        print("completed",n,flush=True)


def summarize(rows):
    pop=design()
    book={(v["task"],v["mask"],v["phase"],v["arm"]):v for v in rows}
    expected={(n,m,p,a) for n in WAREHOUSE for m,p in product(set(pop[n]),PHASES)
              for a in (ARMS if m[0]==m[3]=="1" else ("intermediate","full"))}
    if set(book)!=expected or len(rows)!=len(expected):
        raise ValueError("Missing or duplicated control")
    for (n,m,p,a),v in book.items():
        ref=book[n,m,p,"intermediate"]
        if (not v["complete"] or v["missing"] or v["thin"] or v["external_primary_control"]
                or v["release"]!=ref["release"] or v["fields"]!=4+m.count("1") or
                v["width"]!=ref["width"] or v["calls"]!=1+len(v["widths"]) or
                v["shots"]!=ref["shots"] or abs(v["travel"]-ref["travel"])>.001):
            raise ValueError(("Uncontrolled change",n,m,p,a))
        if v["joined"] and (v["reason2"]!="stationary-denial" or a!="map" or v["widths"][-1]!=2
                            or v["calls"]+1!=ref["calls"] or v["legs_split"]):
            raise ValueError("Ineligible change")
        if a=="full" and (v["legs"]!=ref["legs"] or v["widths"]!=ref["widths"]):
            raise ValueError("Lost strong overlap")
    for n in WAREHOUSE:
        for subset in ("all","release-both-ends","only-both-ends"):
            for p in ("all",*PHASES):
                keys=[(n,m,k) for m in pop[n] for k in PHASES if p in ("all",k) and
                      (subset=="all" or m=="1001" or subset=="release-both-ends" and m[0]==m[3]=="1")]
                for a in (("intermediate","full") if subset=="all" else ARMS):
                    group=[book[k+(a,)] for k in keys]
                    def gain(other,key="elapsed"):
                        return mean(book[k+(other,)][key]-book[k+(a,)][key] for k in keys)
                    def avg(key):
                        return mean(v[key] for v in group)
                    yield dict(task=n,support=subset,clock=p,policy=a,cells=len(set(keys)),
                           fraction=len(keys)/len(pop[n])/(len(PHASES) if p=="all" else 1),
                           elapsed=avg("elapsed"),wait=avg("wait"),count=avg("calls"),
                           time_over_nominal=gain("nominal") if subset!="all" else None,
                           time_over_transit=gain("intermediate"),moves_over_transit=gain("intermediate","travel"),
                           changed=avg("joined"),used_intermediate=avg("legs_split"),cpu_ms=avg("cpu_ms"),
                           clipped=sum(book[k+(a,)]["clipped"] for k in set(keys)))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    raw=args.prefix.with_suffix(".jsonl")
    bank=cameras()
    if not args.read:
        with raw.open("x") as out:
            for row in run(bank,list(shares(verified()))):
                print(json.dumps(row,allow_nan=False),file=out,flush=True)
    items=lines(raw)
    result=list(summarize(items))
    save(args.prefix,"ELIGIBILITY",capabilities(bank))
    save(args.prefix,"TERMINAL",result)
    print(len(items),"missions",sum(r["joined"] for r in items),"changes")
