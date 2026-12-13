"""A terminal two-source continuation of the V8 receipt policy.

The first ordinary answer has just made one read of a *held* image legal.
A second outstanding observation is required independently and is the final
stop. Compare staying, starting a read while moving, and moving before a
joint read. Neither the original move nor an existing submission is replaced.
"""
from math import isfinite
from statistics import median
from time import perf_counter

from .evidence import HEADINGS
from .experience import Sample,Price,choose,entry_stress,windows
from .history import percentile
from .proof import Load,Limits,Segment,certify


def witness(tail,state,opts,until):
    """Check a common bounded retry on either or both fields. Charge no
    overlap to the feasibility bound. Even if the unreturned service fails to
    release work, a fresh visit to both places and a final read must fit.
    """
    a,b=tail.current,tail.target
    leg=abs(HEADINGS[a]-HEADINGS[b])*opts["turn_limit"]
    image=opts["shutter_limit"]
    ask=opts["service_limit"]+opts["check_limit"]
    result={}
    for mode in ("W","G","D"):
        # W/G collect a new first frame. D reuses the first frame unchanged.
        # G can already be at B with a frame when a missing A is revealed.
        norm=leg+(image+ask)*(1 if mode=="D" else 2)
        retry=norm+image+ask
        if mode=="G":
            retry+=2*leg+image
        elif mode=="D":
            retry+=2*leg+image+ask
        cases={("both",):Load(norm,sends=1 if mode=="D" else 2,exit=b),
               ("repair",):Load(retry,sends=3,exit=b)}
        step=Segment("two-source-final-handoff",("reply",),cases,entry=a,exit=b)
        proof=certify((step,),{"reply":("both","repair")},{"reply":0.},
            Limits(state["remaining"],sends=state["sends"],origin=a,destination=b),
            prefix=Load(opts["check_limit"],exit=a),until=until)
        result[mode]=dict(admitted=proof.admitted,reason=proof.reason,
                          bound=proof.bound if isfinite(proof.bound) else None,leaves=proof.leaves)
    return result


def select_pair(tail,history,state,opts,prices,started,*,method):
    """Paired decision after a confirmed release. Only the action D is new:
    if it loses to either available alternative, the next ordinary event
    retains control and re-prices W vs G after an actual fresh capture.
    """
    until=started+opts["compute_ms"]/1000
    proof=witness(tail,state,opts,until)
    result=dict(selected="wait",branch_order="W",tail=dict(target=tail.target),
                proof=proof,scores={},why="unverified-handoff",terminal_pair=True,
                entry_stress=history.get("entry_stress"))
    if not all(p["admitted"] for p in proof.values()):
        return result
    a,b=tail.current,tail.target
    first=[a,tail.pending[0]]
    second=[b,tail.subsequent[0]]
    prior=[x for x in history.get("receipt_workloads",[]) if x["first"]==first]
    single=[x for x in prior if x["second"] is None]
    joint=[x for x in prior if x["second"]==second]
    # No unobserved success is imputed. Include *all* eligible co-reads
    # even when a response failed to contain the expected pair.
    follow=[x for x in history["medium"] if x["n"]==3 and x.get("phase")=="continuation"]
    result.update(why="insufficient-receipt-support",samples=dict(
        single=len(single),joint=len(joint),next_read=len(follow),
        joint_blocks=len({r["block"] for r in joint})))
    if (len(single)<opts["min_medium"] or len({r["block"] for r in single})<2
            or len({r["block"] for r in joint})<opts["min_pair"]
            or any(not x["complete"] or not 0<x["seconds"]<=opts["service_limit"] for x in single+joint)
            or any(not r["ok"] for r in history["medium"]) or history["archival_motion"]["fail"]
            or len(follow)<opts["min_medium"] or len({v["block"] for v in follow})<2):
        return result
    # The dispatch sizes reflect the native loop, which carries two recent
    # images in addition to its current one. No future service clock is used.
    later=[x["duration"] for x in follow]
    joint_time=median(x["seconds"] for x in joint)
    slow_joint=max(x["seconds"] for x in joint)*opts["pair_inflation"]
    outbound=prices.motion[a+b]
    return_leg=prices.repeat.get(b+a,prices.motion[b+a])
    again=prices.repeat.get(a+b,outbound)
    cohort=[Sample("single-%d"%i,r["block"],r["seconds"],("normal",))
            for i,r in enumerate(single)]
    groups=windows(cohort,n=opts["resamples"],minimum=opts["min_medium"])
    fast=min(x.duration for x in cohort)
    groups["quick-separate"]=[Sample("quick","stress",fast,("fast",))]
    # The original front-end failure affects both paths. A *separate*
    # missing-field stress charges only the co-read for a complete revisit.
    mid=median(x.duration for x in cohort)
    groups["partial-reading"]=[Sample("usual","stress",mid,("normal",),weight=.9),
                               Sample("missed","stress",mid,("lost",),weight=.1)]
    for i,tour in enumerate(history.get("tours",[])[-opts.get("max_tours",16):]):
        if a+b in tour["moves"] and tour.get("captures"):
            key="tour-%03d"%i
            groups[key]=[Sample(key,key,fast,("tour",tour["moves"][a+b],median(tour["captures"])))]
    result["samples"].update(pair_median=joint_time,stress_time=slow_joint,quick_first=fast,
        next_quartile=percentile(later,.25),move=outbound,photo=prices.photo,
        assumptions="failure charge shared, missing answers charged only to the pair")
    def cost(mode,s):
        kind=s.outcome[0]
        move,photo=s.outcome[1:] if kind=="tour" else (outbound,prices.photo)
        stress=kind in ("tour","fast")
        first_read=s.duration+prices.verify
        next_read=(percentile(later,.25) if stress else median(later))+prices.verify
        if mode=="W":
            t=photo+first_read+move+photo+next_read
        elif mode=="G":
            # Optimistic overlap for the competing eager route.
            t=photo+max(first_read,move+photo)+next_read
        else:
            t=move+photo+(slow_joint if stress else joint_time)+prices.verify
            if kind=="lost":
                t+=return_leg+again+2*(photo+next_read)
        fail=float(t>state["remaining"])
        t=min(t,state["remaining"])
        return entry_stress(Price(t,t,fail,fail),history,state["remaining"])
    def against(mode):
        return choose(mode,["D"],groups,cost,margin=opts["margin"],max_risk=opts["risk"],
                      overhead=opts["compute_ms"]/1000)["scores"]["D"]
    reference="G" if method!="without-early" else "W"
    result.update(why="preserve-existing-order",reference=reference,scores={"D":against("W")},
                  against_reference=against(reference))
    if method=="without-history":
        result.update(why="fixed-early-first")
    elif result["scores"]["D"]["accepted"] and result["against_reference"]["accepted"]:
        result.update(branch_order="D",selected="defer",why="paired-bound")
    result["compute_ms"]=(perf_counter()-started)*1000
    if perf_counter()>until:
        result.update(selected="wait",branch_order="W",why="budget-expired")
    return result
