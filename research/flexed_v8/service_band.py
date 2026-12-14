"""Conditional service cost on approved, same-role single readings.

All cameras, grants and reservations are independent of this estimate.
No assumptions of motion in the reference plan are weakened.
"""
from collections import defaultdict
from math import isfinite


def envelope(history,opt):
    """Keep failures in the risk count, never use them as fast answers.

    Within each attachment count, one earlier layout receives one vote.
    Replace one layout mean with either extreme observed service. This is
    a sensitivity range for the *mean*, not a confidence interval or a
    prediction of the duration of the next call. Take the union for both
    possible widths. An unknown response shape or missing evidence disables
    this estimate. Keep the legacy time and reservation calculations intact.
    """
    by_width={k:defaultdict(list) for k in (3,4)}
    observed=[]
    stops=defaultdict(list)
    for row in history.get("mobile",()):
        block=row["block"]
        if row["role"]!="D" or block.endswith("/original"):
            continue
        group=block.split("/")[0]
        width=row["n"]
        d=row["duration"]
        if (not group or type(width) is not int or width not in by_width
                or type(d) not in (int,float) or not isfinite(d) or d<=0):
            return None
        abort=row["status"] in ("timeout","network_error")
        stops[group].append(int(abort))
        if abort:
            continue
        if row["status"]!="complete" or row.get("outcome") is not True or d>opt["service_bound"]:
            return None
        by_width[width][group].append(d)
        observed.append(d)
    if any(len(g)<max(2,opt["min_rows"]) for g in by_width.values()):
        return None
    a,b=min(observed),max(observed)
    shapes={}
    for width,groups in by_width.items():
        means=[sum(c)/len(c) for c in groups.values()]
        n=len(means)
        shapes[str(width)]=dict(groups=n,completed=sum(map(len,groups.values())),
            low=max(a,(sum(means)-max(means)+a)/n),high=min(b,(sum(means)-min(means)+b)/n))
    rates=[sum(group)/len(group) for group in stops.values()]
    worst=max(sum(rates)/len(rates),(sum(rates)-min(rates))/(len(rates)-1))
    return dict(widths=shapes,minimum_s=a,maximum_s=b,
                low_s=min(g["low"] for g in shapes.values()),high_s=max(g["high"] for g in shapes.values()),
                losses=sum(map(sum,stops.values())),attempts=sum(map(len,stops.values())),
                stress_outage=worst)


def difference(cheap,dear,parallel,band):
    """Mean time advantage, conditional on completed single readings.

    With reference body cost x, even full overlap takes at least
    max(x,E[T]). For proposal y, absent overlap costs y+E[U]. On a
    supported parallel edge the chord of max(y,u) across the observations
    upper bounds E[max(y,U)]. T and U may have different means. No
    independence across calls, limbs or layout votes is needed.
    """
    a,b,low,high=(band[k] for k in ("minimum_s","maximum_s","low_s","high_s"))
    if not 0<a<=low<=high<=b or not all(isfinite(k) and k>=0 for k in (cheap,dear,a,b)):
        raise ValueError("Invalid time envelope")
    if not parallel:
        bill=dear+high
    elif a==b:
        bill=max(a,dear)
    else:
        bill=(max(dear,a)*(b-high)+max(dear,b)*(high-a))/(b-a)
    return max(cheap,low)-bill
