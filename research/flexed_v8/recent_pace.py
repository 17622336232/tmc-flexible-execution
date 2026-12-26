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


def receipt(signal,clock,now,step,packet):
    """Consume a *completed* service stamp, not the later arrival at a pose."""
    submitted=getattr(signal,"written_at",None)
    sent=getattr(signal,"sent_at",None)
    if (packet!=(step,True) or not clock or len(clock)!=3 or clock[0]!=step
            or not all(type(x) in (float,int) and isfinite(x)
                       for x in (submitted,sent,clock[1],clock[2],now))
            or sent!=clock[1] or not 0.<=sent<=submitted<clock[2]<=now):
        return None
    return clock[2]-submitted


def eligible(work):
    """Do not pool named searches, terminal checks or different instruments."""
    from .scalar_read import enabled
    opt=work.loop.options
    if (not opt.get("local_series") or not opt.get("require_write") or not opt.get("typed_camera")
            or not work.plan or work.plan.named or work.plan.collective or work.plan.batch
            or work.historical or len(work.group)!=1 or not work.valid()):
        return False
    site=work.group[0]
    r=work.robot
    return bool(site in work.plan.order and site.startswith("S") and r.timing_scope
                and r.timing_scope.applies(work.bound_task,r)
                and not (getattr(r,"scalar_camera",False) and enabled(r,work.book.schema.name(site))))


def proposal(work,signal,history,settings):
    """Use one age origin per request. No foreign instrument fallback after a shift."""
    if not eligible(work) or getattr(signal,"written_at",None) is None:
        return settings
    rows=post_series(history,work.book.schema)
    if len({r.block for r in rows if r.status=="complete"})<settings["min_rows"]:
        return settings
    cutoff=settings["local_deadline_s"]-(signal.written_at-signal.sent_at)
    if not isfinite(cutoff) or cutoff<=0.:
        return settings
    previous=tuple(work.completed_primary.values())
    adjust=pace(rows,previous,settings["min_rows"]) if settings.get("recent_pace") else 1.
    return dict(settings,current_samples=changed(rows,adjust,cutoff),time_factor=adjust,
                prior_primary=len(previous),local_cutoff=cutoff)
