"""Final pair with no remaining acquisition, evaluated only after release.

At a local safe point the first detail has been saved and the other
is already under the camera. Neither has been read. There is no motion
left to hide under the first read. Reserve service and failure resources
conservatively even when the general certificate charges a second shot.
"""
from dataclasses import replace
from time import perf_counter

from .conditional_material import Source
from .conditional_choice import reserve
from .detail_timing import estimate
from .scalar_read import enabled,shape


def candidate(work):
    r,b,loop,p=work.robot,work.book,work.loop,work.plan
    opts=loop.options
    scope=getattr(r,"timing_scope",None)
    if (not work.historical or not loop.held or loop.releases or work.saved
            or not authorized(work)):
        return None
    t=perf_counter()
    stop=t+opts["compute_ms"]*.001
    facts=dict(b.facts)
    older,item=work.historical
    at=r.active()
    jobs=(older.site,at)
    if (work.group!=(older.site,) or not set(p.order)<=set(facts) or len(set(jobs))!=2
            or set(jobs)!={k.name for k in b.outstanding}
            or not all(k in p.follow and k not in facts and b.schema.name(k)==b.schema.second
                       and b.permits(k) and r.may_capture(k) for k in jobs)
            or not older.check(r,item,for_read=True)):
        return None
    try:
        here=Source.capture(r,loop.held)
    except ValueError:
        return None
    if (not here.check(r,loop.held,for_read=True) or older.available>here.started
            or older.token==here.token or not r.fresh()):
        return None
    # The same visible result must be the next job in the original.
    # Dropping an already spent priority must not cancel another obligation.
    alt=replace(p,combine_follow=True,priority="",immediate_follow="",
                follow=jobs+tuple(k for k in p.follow if k not in jobs))
    initial={p.route(facts,w,work.delayed) for w in p.active_bits(facts)}
    changed={alt.route(facts,w,work.delayed) for w in alt.active_bits(facts)}
    if initial!={((jobs[0],),(jobs[1],))} or changed!={(jobs,)}:
        return None
    sig=shape(b.schema,b.schema.second)
    rows=[v for v in r.costs.prior.get("detail_pairs",()) if v["shape"]==sig]
    live=work.frame()
    frame=replace(live,seconds=live.seconds-(stop-t))
    quote=estimate(rows,"each",0.,opts,parallel=False)
    quote.update(preferred="each",sites=jobs,estimator="two-released-photos")
    if quote["selected"]=="together":
        for key,paths in (("reference",initial),("proof",changed)):
            # The generic reserve is intentionally allowed to overcharge
            # for motion here. It cannot excuse a missing frame/return.
            witness=reserve(paths,frame,r.flight.goals,opts,stored=jobs,historical=True,until=stop)
            quote[key]=witness
            if not witness["ok"]:
                quote.update(selected="each",why="joint-limit")
                break
        now=work.frame()
        if (not work.valid() or scope!=r.timing_scope or b.facts!=facts
                or r.active()!=at or not loop.held or frame.seconds>now.seconds
                or frame.sends!=now.sends or frame.motion!=now.motion
                or not all(b.permits(k) and r.may_capture(k) for k in jobs)
                or not older.check(r,item,for_read=True) or not here.check(r,loop.held,for_read=True)):
            quote.update(selected="each",why="state-moved")
    quote.update(compute_s=perf_counter()-t)
    if perf_counter()>=stop:
        quote.update(selected="each",why="calculation-limit")
    take=quote["selected"]=="together"
    if take:
        return alt,here,quote
    r.log("selection",stage="detail-grouping",step=loop.step,changed=False,**quote)
    return None


def authorized(work):
    """Only the live controller can bind the instruction and measuring port."""
    r,loop,p=work.robot,work.loop,work.plan
    sc=getattr(r,"timing_scope",None)
    opt=loop.options
    return bool(opt.get("ready_pair") and opt.get("measured_details") and not
                (opt.get("disable_grouping") or opt.get("disable_experience"))
                and work.valid() and loop.method=="flexed" and sc and sc.combine and sc.parallel
                and p.finish and p.gated and not (p.named or p.combine_follow or p.collective)
                and not (r.pending_confirmation or r.confirming or r.owed_rechecks)
                and enabled(r,work.book.schema.second))


def forecast(calendar,old,dest,until):
    """Conservative continuation after a real or projected first shutter.

    The pending answer may still rule out the saved view. Only the
    two-required branch receives this saving. Waiting can either travel
    and group both photos, or overlap the entire transfer with reading
    the first. Against either option the gain on that branch is bounded
    by min(transfer, serial - grouped), less the new grouping check.
    No extrapolation to incompatible cameras or censored panels.
    """
    f,opt=calendar.frame,calendar.options
    schema=calendar.schema
    shapes=calendar.costs.prior.get("camera_shapes",{})
    field=schema.second
    sig=shape(schema,field)
    if (shapes.get(field)!=sig or schema.name(old)!=field or schema.name(dest)!=field
            or old not in calendar.plan.follow or dest not in calendar.plan.follow):
        return None
    rows=[v for v in calendar.costs.prior.get("detail_pairs",()) if v["shape"]==sig]
    q=estimate(rows,"each",0.,opt,parallel=False)
    if q["selected"]!="together":
        return None
    # Re-enable a full service and repair check after arrival, at upper
    # bounds. A predicted future permission never authorizes a send.
    m=opt["move_bound"]
    extra=opt["compute_ms"]*.001
    seconds=f.seconds-m-opt["photo_bound"]-opt["service_bound"]-3*opt["check_bound"]-extra
    post=replace(f,at=dest,pending=False,motion=f.motion-m,sends=f.sends-1,seconds=seconds)
    for route in (((old,),(dest,)),((old,dest),)):
        witness=reserve({route},post,calendar.costs.goals,opt,stored=(old,dest),historical=True,until=until)
        if not witness["ok"]:
            return None
    # Minimum per paired layout additionally protects against unknown
    # correlation between the detail clocks and the current response.
    delta=min(sum(j["duration"] for j in v["each"])-v["together"][0]["duration"] for v in rows)
    return delta-extra if delta>extra else None
