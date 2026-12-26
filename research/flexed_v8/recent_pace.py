"""An empirical within-mission adjustment for *comparable* camera clocks.

The shared multiplicative shift has a one-observation prior at log rate 0.
Only prior successful post-write durations from this role enter the state.
The clock shifts whole samples without replacing their outcome or block.
Do not speed up a failure, or impute a reading beyond the closing time.
"""
from dataclasses import replace
from math import exp,isfinite,log
from .experience import Sample


def post_series(panel,schema):
    """Only same-sensor, same-role, single images, including failed panels.

    Keep an early instrument reading even if the rest of that mission
    later needed a controller. Multiple programs on the same layout do
    not increase its weight. Post-write clocks exclude failed connects.
    """
    from .phase_history import camera_rows
    from .conditional_choice import balance_layouts,post_write
    rows=[]
    for c in camera_rows({"series":panel},schema):
        if c["n"]!=1:
            continue
        t=post_write(c)
        if t is None:
            if c["write_s"] is None and c["status"] in ("timeout","failed","server_is_overloaded"):
                continue
            return []
        if not (isfinite(t) and t>=0. and (c["status"]!="complete" or
                t>0. and len(c["outcome"])==1)):
            return []
        status="censored" if c["status"]=="timeout" else c["status"]
        rows.append(Sample(str(len(rows)),c["block"],t,tuple(c["outcome"]),status))
    return balance_layouts(rows)


def quantile(events,q):
    total=sum(s.weight for s in events)
    if not total or not 0<=q<=1:
        raise ValueError("No supported time distribution")
    remaining=total*q
    for s in sorted(events,key=lambda r:r.duration):
        remaining-=s.weight
        if remaining<=0.:
            return s.duration
    return max(s.duration for s in events)


def pace(data,past,minimum):
    successful=[v for v in data if v.status=="complete" and v.duration>0.]
    if (not past or len({v.block for v in successful})<minimum
            or any(type(d) not in (float,int) or not isfinite(d) or d<=0 for d in past)):
        return 1.
    reference=quantile(successful,.5)
    return exp(sum(log(d/reference) for d in past)/(1.+len(past)))


def changed(data,scale,cutoff):
    """An immutable sensitivity set. Never erase failures or censored jobs."""
    if not isfinite(scale) or not scale>0 or not 0<cutoff or not isfinite(cutoff):
        raise ValueError("Not a service clock")
    result=[]
    for v in data:
        if v.status!="complete":
            result.append(v)
        elif v.duration*scale>=cutoff:
            result.append(replace(v,duration=cutoff,status="censored",outcome=(),context=()))
        else:
            result.append(replace(v,duration=v.duration*scale))
    return result
