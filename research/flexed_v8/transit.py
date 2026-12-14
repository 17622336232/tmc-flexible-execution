"""Release a common first leg of an already-required multi-leg action.

The public navigation routine chooses the leg. This module neither invents a
route nor approves a physical goal. There is no request for the waypoint and
no photograph to credit on arrival there.
"""
from math import isfinite
from statistics import mean
from time import perf_counter

from .mobile import shell
from .inbound import hops


def ready(s,target):
    """The two different visits were released before this request."""
    return bool(s.shutter and s.at.startswith("D") and target and target.startswith("D")
               and s.at!=target and s.order and len(set(s.order))==len(s.order)
               and s.age>=0 and all(type(s.facts.get(k)) is bool for k in s.order)
               and all(s.facts.get(shell(k)) is True for k in (target,s.at))
               and set(s.work())=={s.at,target})


def capacity(s,target,via,opt,*,repairs=1):
    """Bound return to origin, all reserved retries, remaining task and final confirmation.

    The unresolved read can leave the leg useful or require a reversal. Do
    not assume that a cached map clearance also applies in the reverse
    direction. Allow a hop per intervening bay, plus an undo and re-read.
    """
    if (not ready(s,target) or type(repairs) is not int or not 1<=repairs<=3 or via not in s.order
            or any(not isfinite(x) or x<0 for x in (s.age,s.remaining,s.motion_left,s.sends))
            or not min(int(s.at[1:]),int(target[1:]))<int(via[1:])<max(int(s.at[1:]),int(target[1:]))):
        return dict(ok=False,why="not-common")
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    first=max(max(0.,a-s.age),m+c)+c
    finish=h+p+a+2*c
    def cost(undo):
        # Keep a new read for a failed current field, or for a failed final
        # close-up if the current one succeeds. Unknowns cannot release H.
        legs=hops(via,s.at)+hops(s.at,target) if undo else hops(via,target)
        t=first+legs*(m+c)+(repairs+1)*(p+a+2*c)+finish
        return dict(seconds=t,motion=(1+legs)*m+h,sends=repairs+2)
    routes={"continue":cost(False),"undo":cost(True)}
    high={k:max(v[k] for v in routes.values()) for k in ("seconds","motion","sends")}
    why=("requests" if high["sends"]>s.sends else "motion" if high["motion"]>=s.motion_left
         else "time" if high["seconds"]>=s.remaining else "covered")
    return dict(ok=why=="covered",why=why,branches=routes,retained_repairs=repairs,**high)


def savings(samples,age,forward,undo,fee,minimum):
    """Conditional on the request still being outstanding.

    Preserve complete trajectories in each leave-one-group-out calculation.
    A terminal timeout cannot complete the task for either policy. An
    observed rejection or one additional unobserved reversal loses both legs.
    """
    if (not all(isfinite(v) and v>=0 for v in (age,forward,undo,fee)) or min(forward,undo)<=0
            or any(not isfinite(r["duration"]) or r["duration"]<=0 or
                   r["status"] not in ("continues","restore","timeout","network_error") for r in samples)):
        return dict(reason="invalid-support")
    alive=[v for v in samples if v["duration"]>age]
    groups=sorted({v["group"] for v in alive})
    if len(groups)<3:
        return dict(reason="no-independent-support",alive=len(alive),groups=len(groups))
    prices=[]
    for omit in [None]+groups:
        subset=[v for v in alive if v["group"]!=omit]
        if len(subset)<minimum or len({v["group"] for v in subset})<2:
            return dict(reason="low-support",alive=len(alive),groups=len(groups))
        values=[]
        for row in subset:
            if row["status"] in ("timeout","network_error"):
                values.append(0.)
            elif row["status"]=="continues":
                values.append(min(forward,max(0.,row["duration"]-age-fee))-fee)
            else:
                values.append(-forward-undo-fee)
        # Keep a real extra reversal adverse case, not an invented
        # additional success. This is a sensitivity bound, not a CI.
        prices.append(mean(values+[-forward-undo-fee]))
    return dict(reason="matched",gain=min(prices),untrimmed=prices[0],groups=len(groups),alive=len(alive),
                assumed_extra_reversal=True,timed_out=sum(q["status"]=="timeout" for q in alive),
                disconnected=sum(q["status"]=="network_error" for q in alive))


def select(s,target,via,costs,opt,method,*,repairs=1):
    start=perf_counter()
    proof=capacity(s,target,via,opt,repairs=repairs)
    choice=dict(selected="wait",why=proof["why"],proof=proof,at=s.at,via=via,target=target,age=s.age)
    if proof["ok"] and method in ("prefetch","without-history"):
        choice.update(selected="transit",why="fixed-legal")
    elif proof["ok"] and method=="flexed":
        pre=costs.travel(s.at,via)
        post=costs.travel(via,s.at)
        risk=savings(costs.prior.get("two_released",[]),s.age,pre,post,
                     opt["compute_ms"]/1000.,opt["min_rows"])
        choice.update(risk=risk,why=risk["reason"])
        if risk["reason"]=="matched":
            if risk["gain"]>opt["margin"]:
                choice.update(selected="transit",why="expected-saving")
            else:
                choice.update(why="preserve")
    choice["compute_s"]=perf_counter()-start
    if choice["compute_s"]>opt["compute_ms"]/1000.:
        choice.update(selected="wait",why="calculation-limit")
    return choice
