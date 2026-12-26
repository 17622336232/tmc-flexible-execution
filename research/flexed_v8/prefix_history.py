"""Condition the next mandatory move on a *joint archive* of earlier sweeps.

The decision maker sees the array of earlier measured series and the
present accepted prefix only. No assertion about the identity or
physical status of today's unknown items. Unsupported tails retain zero
positive credit. Hard feasibility remains exhaustive over all outcomes.
"""
from math import isfinite
from time import perf_counter
from .experience import Sample,survival,windows


def signals(values,plan,schema):
    if plan.gated:
        if not all(schema.valid(schema.first,v) for v in values):
            return None
        return tuple(schema.matches(v) for v in values)
    expected=dict(plan.filters).get("blocked")
    if type(expected) is not bool or not all(type(v) is bool for v in values):
        return None
    return tuple(v is expected for v in values)


def applicable(plan,current,known,program,paths,changed,settings):
    """Restrict to a determined next full-row view with no order change."""
    if (not settings.get("prefix_history") or not settings.get("support_groups")
            or not settings.get("require_write") or not settings.get("typed_camera")
            or not settings.get("reuse_intervals") or not plan.combine_follow
            or plan.batch or not plan.delay or plan.named or plan.collective
            or not plan.advance or not plan.finish or plan.priority or plan.immediate_follow
            or len(plan.order)!=4 or not all(k.startswith("S") for k in plan.order)
            or len(current)!=1 or program.mode!="G" or program.follow or program.released_first
            or not program.later or not paths or changed!=paths):
        return False
    index=len(known)
    return (index<3 and set(known)==set(plan.order[:index]) and all(type(v) is bool for v in known.values())
            and current==(plan.order[index],) and program.visits==(plan.order[index+1],)
            and all(route[:2]==(current,program.visits) for route in paths))


def conditional(plan,known,schema,series,age,options,until,*,written):
    """Bind service duration, returned sign and path count to the same job.

    The stored archive contains order of acquisition, not site identity.
    Match *in acquisition order* on the earlier signs and current index.
    A second method on a layout does not give that layout a second vote.
    A future incomplete prefix never grants the unknown part of a row.
    """
    from .panel_timing import typed
    index=len(known)
    prefix=tuple(known[k] for k in plan.order[:index])
    episodes=[]
    seen=set()
    for panel in series:
        if perf_counter()>=until:
            return {},dict(status="calculation-limit")
        if panel["field"]!=schema.name(plan.order[0]):
            continue
        block=panel["block"]
        if block in seen:
            raise ValueError("More than one block for a historical layout")
        seen.add(block)
        potential=[]
        for trace in panel["each"]:
            obs=trace["observations"]
            if (len(obs)<=index or trace["scope"]!="instrument"
                    or any(o["scope"]!="instrument" for o in obs[:index+1])):
                continue
            if (len(trace["duration"])!=len(obs) or len(trace["write_s"])!=len(obs)
                    or len(obs)>4 or any(o["status"]=="complete" and len(o["outcome"])!=1 for o in obs)):
                return {},dict(status="incompatible-attachment")
            prev=obs[:index]
            if any(o["status"]!="complete" for o in prev):
                continue
            earlier=signals([o["outcome"][0] for o in prev],plan,schema)
            if earlier is None:
                return {},dict(status="unknown-reading")
            if earlier!=prefix:
                continue
            duration=trace["duration"][index]
            submitted=trace["write_s"][index]
            if (type(duration) not in (float,int) or not isfinite(duration)
                    or not 0<duration<=options["service_bound"]):
                return {},dict(status="invalid-duration")
            if written:
                if submitted is None:
                    # A true pre-write failure cannot occur *after* a
                    # witnessed write. Missing clock on a returned answer
                    # is measurement failure rather than zero latency.
                    if obs[index]["status"] in ("timeout","failed","server_is_overloaded"):
                        continue
                    return {},dict(status="missing-write")
                if type(submitted) not in (float,int) or not 0<=submitted<=duration:
                    return {},dict(status="invalid-write")
                duration-=submitted
            c=obs[index]
            context=()
            if (typed(trace) and not panel["disagreement"] and trace["status"]=="complete" and len(obs)==4
                    and all(o["status"]=="complete" for o in obs)):
                raw=[o["outcome"][0] for o in obs]
                signs=signals(raw,plan,schema)
                if raw!=trace["values"] or signs is None:
                    return {},dict(status="conflicting-panel")
                # Do not use the old location of the positive item. Take the
                # least favourable compatible placement of its count.
                context=(sum(signs),)
            status="censored" if c["status"]=="timeout" else c["status"]
            potential.append((duration,tuple(c["outcome"]),status,context))
        for j,(t,answer,status,context) in enumerate(potential):
            episodes.append(Sample(str((block,j)),block,t,answer,status,1./len(potential),context=context))
    live,censored=survival(episodes,age)
    count=len({v.block for v in live if v.context})
    detail=dict(matched=count,rank=index+1,rows=len(live),ambiguous=len(censored),
                incomplete=sum(not v.context for v in live))
    if count<options["min_rows"] or censored:
        return {},dict(detail,status="insufficient-surviving-series")
    # Only a complete returned field creates positive value. Unknown
    # controller handback after an unresolved *current* field may have
    # different costs. Never assume it can be repaired here.
    if any(v.status not in ("complete","censored","server_is_overloaded") for v in live):
        return {},dict(detail,status="uncertain-recovery")
    groups=windows(live,n=options["resamples"],minimum=options["min_rows"])
    return groups,dict(detail,status="joint-by-layout")
