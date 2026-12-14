"""Price real ordered services on the same flight and one active service slot.

An episode is the sampling unit inside a layout. No future diagnosis,
current-layout clock, or simulated cost sample enters the history. Both
the role estimate and a stress that assigns the global upper duration to
all three-photo calls are retained. Compare against the stronger baseline.
"""
from collections import defaultdict
from math import isfinite
from statistics import median,mean

from .sweep import forward


def robust(grouped):
    """Omit each entire layout, including all of its repeated arms together."""
    per=[mean(v) for v in grouped.values()]
    if len(per)<2:
        raise ValueError("Insufficient layouts")
    return min(median(per),(sum(per)-max(per))/(len(per)-1))


def empirical_scenarios(state,h,minimum):
    n=len(state.order)
    # Timed front roles are currently supported on the six-bay task only.
    if n!=6:
        return None
    samples=[]
    for row in h.get("ordered_fronts",()):
        if row["count"]!=n or row["status"]!="single":
            continue
        times=row["duration"]
        if (len(times)!=n or any(not isfinite(v) or v<=0 for v in times)
                or not 0<=row["credit"]<=times[-1]):
            return None
        samples.append(row)
    if len({r["group"] for r in samples})<minimum:
        return None
    tails=h.get("terminal_triples",())
    if (len({r["group"] for r in tails})<minimum or
            any(not r["terminal"] or not r["ok"] or not isfinite(r["duration"])
                or r["duration"]<=0 or r["source"] not in ("mobile","fixed") for r in tails)):
        return None
    return samples,max(r["duration"] for r in tails),len({r["group"] for r in tails})


def adjust(state,costs,opt,values,legs,shot):
    """Require a positive gain even when the slowest service lands last.

    For the single-question baseline allow all adjacent movement except
    the first when the independent capacity check disallows it. Also show
    the fully parallel stress, even at an infeasible opening. Count actual
    terminal departures on matched trajectories or the optimistic pooled
    credit, whichever helps that baseline more in aggregate.
    """
    from .frontier_batches import forecast
    support=empirical_scenarios(state,costs.prior,max(4,opt["min_rows"]))
    if not support or not values:
        # A new policy cannot take a shortcut on missing terminal evidence.
        return []
    samples,last,layouts=support
    count=len(forward(state))
    if len(legs)!=count-1:
        raise ValueError("Flight service mismatch")
    # The global upper duration also includes the additional calibration.
    clock=dict(values[0]["worst_clock_s"])
    clock[3]=max(clock[3],last)
    cost_by_group={}
    for v in values:
        widths=tuple(v["widths"])
        offset=tuple(sum(widths[:j]) for j in range(len(widths)))
        if sum(widths)!=count:
            raise ValueError("Different pending work")
        cells=defaultdict(lambda:defaultdict(list))
        prices=[]
        for row in samples:
            t=row["duration"][-count:]
            ideal=sum(max(a,b) for a,b in zip(t,legs+[0.]))
            penalty=0. if v["opening_already_available"] else min(t[0],legs[0])
            def amount(tail):
                # One real ordered sample supplies every unchanged single
                # in this continuation. The other calls get their own price.
                def service(i,k):
                    if k==1:
                        return t[offset[i]]
                    return tail if k==3 and i==len(widths)-1 else clock[k]
                return forecast(widths,legs,[shot]*count,service)["seconds"]
            measured=amount(last)
            adverse=amount(clock[3]) if widths[-1]==3 and last!=clock[3] else measured
            prices.append(measured)
            for credit,name in ((row["credit"],"path"),(v["terminal_credit_s"],"pooled")):
                ref=ideal-min(t[-1],credit)
                cells["role-"+name][row["group"]].append(ref+penalty-measured)
                cells["upper-"+name][row["group"]].append(ref+penalty-adverse)
                cells["ideal-"+name][row["group"]].append(ref-adverse)
        by={k:robust(h)*(1-v["shared_interruption"])-v["applied_cost_s"] for k,h in cells.items()}
        gain=min(w for k,w in by.items() if not k.startswith("ideal-"))
        ideal=min(w for k,w in by.items() if k.startswith("ideal-"))
        v.update(marginal_s=v["shared_s"],orders=len(cells["upper-path"]),terminal_sources=layouts,
                 role_upper_s=last,upper_s=clock[3],price_s=median(prices),timing_scenarios=by,
                 shared_s=gain,ideal_s=ideal,gap_threshold=(gain-opt["margin"])/state.remaining,
                 gain_s=gain-v["risk_delta"]*state.remaining,
                 shared_width_stress_s=gain-v["cross_width_risk"]*state.remaining,
                 assumption="One ordered path per sample, same return, conditional on successful service. "
                            "Also require the global worst clock and no measured additional loss.")
        cost_by_group[widths]=v
    return list(cost_by_group.values())
