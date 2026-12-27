"""Timing choice for two *already due* readings with the same terminal state.

The robot does not know whether the next reading will be correct. Admit
a change only on matching earlier paired panels. No history, no change.
"""
from dataclasses import replace
from time import perf_counter
from math import isfinite

from .experience import Sample, Price, choose, windows
from .conditional_choice import Calendar, reserve
from .scalar_read import shape,enabled


def estimate(rows, incumbent, leg, opt, *, parallel=True):
    """Compare service spans, giving each alternative its most favorable overlap.

    A separate reader can move toward the second picture after upload.
    Either picture could be first. To switch to grouped service require
    savings over the fastest such stream. To switch back charge separate
    service at full cost, even without any overlap. Both programs must
    visit both sites once and wait for delivery before going home.
    """
    if not isfinite(leg) or leg<0 or incumbent not in ("together","each"):
        raise ValueError("Invalid service comparison")
    if len({row["block"] for row in rows})!=len(rows):
        raise ValueError("Duplicated service panel")
    if len(rows)<opt["min_rows"]:
        return dict(selected=incumbent,why="insufficient-detail-pairs",blocks=len(rows))
    values=[]
    for i,row in enumerate(rows):
        single,joint=row["each"],row["together"]
        if (not row["agree"] or len(single)!=2 or len(joint)!=1 or any(
                x["status"]!="complete" or type(x["write_s"]) not in (float,int)
                or type(x["duration"]) not in (float,int)
                or not 0<=x["write_s"]<x["duration"]<=opt["service_bound"]
                for x in single+joint)):
            return dict(selected=incumbent,why="unresolved-or-disagreeing-reading",blocks=len(rows))
        serial=sum(s["duration"] for s in single)
        combined=joint[0]["duration"]
        ideal=max(s["duration"]-s["write_s"] for s in single) if parallel else 0.
        overlap=min(leg,ideal)
        values.append(Sample(str(i),row["block"],max(serial,combined),
                             (serial-ideal,serial,combined,serial-overlap)))
    def score(mode,s):
        lower,upper,joint,_=s.outcome
        return Price(lower,upper) if mode=="each" else Price(joint,joint)
    groups=windows(values,n=opt["resamples"],minimum=opt["min_rows"])
    # A slow joint service should remain visible even when individual
    # service sums are also large.
    groups["slow-batch"]=sorted(values,key=lambda s:-s.outcome[2])[:(len(rows)+3)//4]
    selected=choose(incumbent,("each","together"),groups,score,margin=opt["margin"],
                    overhead=opt["compute_ms"]*.001)
    selected.update(blocks=len(rows),leg_s=leg,
                    gain_over_serial_s=sum(s.outcome[1]-s.outcome[2] for s in values)/len(values),
                    gain_over_predicted_s=sum(s.outcome[3]-s.outcome[2] for s in values)/len(values),
                    gain_over_stream_s=sum(s.outcome[0]-s.outcome[2] for s in values)/len(values))
    return selected


def window(robot,plan,scope,due,options):
    """Can a separate service *possibly* use this particular wait?

    Changing an estimate cannot prevent any permitted movement.  The
    historical map rejection frequency is not an admission proof. A
    mutable map, a non-specific error or a potential intermediate leg
    leaves the best-case separate service intact.
    """
    if not plan.advance or not scope.parallel or options.get("disable_advance"):
        return False,"no-concurrent-grant"
    if not options.get("check_pair_window"):
        return True,"permitted"
    if options.get("disable_forward"):
        return False,"no-new-leg"
    if options.get("required_transit"):
        return True,"preserve-intermediate"
    if (len(due)!=2 or due[0]==due[1] or robot.active()!=due[0]
            or not robot.fresh() or not all(robot.may_capture(k) for k in due)):
        return True,"unknown-state"
    # Only a replay platform can currently attest this condition. A
    # live map could accept the very same goal after the next image.
    platform=robot.flight.platform
    if getattr(platform,"fixed_until_movement",False) is not True:
        return True,"mutable-map"
    try:
        platform.check_goal(robot.flight.goals[due[1]])
    except ValueError as error:
        from .arrival import unobserved
        if (unobserved(error) and robot.fresh() and robot.active()==due[0]
                and getattr(platform,"fixed_until_movement",False) is True):
            return False,"stationary-denial"
        return True,"other-rejection"
    except (KeyError,RuntimeError,TypeError):
        return True,"unknown-state"
    return True,"direct"


def offer(work):
    """Called before release. No retained images are discarded or counted twice."""
    loop,book,r,p=work.loop,work.book,work.robot,work.plan
    opt=loop.options
    if (not opt.get("measured_details") or not getattr(r,"scalar_camera",False)
            or loop.method!="flexed" or not p or not p.gated or p.named or not p.finish
            or opt.get("disable_experience") or opt.get("disable_grouping")
            or work.saved or work.historical or loop.releases
            or not enabled(r,book.schema.second)
            or not getattr(r,"timing_scope",None) or not r.timing_scope.combine
            or not work.valid() or not r.costs.shots or not set(p.order)<=set(book.facts)):
        return
    t=perf_counter()
    allowance=opt["compute_ms"]*.001
    end=t+allowance
    scope=r.timing_scope
    facts=book.facts
    # A one-step priority may already have been discharged. Drop it only
    # when the remaining programs are identical for every visible suffix.
    if p.priority or p.immediate_follow:
        from .dual_sensor import opposite
        if (p.priority and p.priority not in facts or
                p.immediate_follow and p.immediate_follow not in facts and
                facts.get(opposite(p.immediate_follow)) is not False):
            return
        clean=replace(p,priority="",immediate_follow="")
        if any(clean.route(facts,w,work.delayed)!=p.route(facts,w,work.delayed)
               for w in p.active_bits(facts)):
            return
        p=clean
    due=tuple(k for k in p.follow if k not in facts and book.permits(k))
    if (len(due)!=2 or set(due)!={q.name for q in book.outstanding} or r.active()!=due[0]
            or not all(r.may_capture(k) for k in due)
            or loop.held and (loop.held[0]["key"]!=due[0] or loop.held[0]["epoch"]!=r.epoch)):
        return
    preferred="together" if p.combine_follow else "each"
    live=work.frame()
    frame=replace(live,seconds=live.seconds-allowance)
    schema=book.schema
    signature=shape(schema,schema.name(due[0]))
    rows=[v for v in r.costs.prior.get("detail_pairs",()) if v["shape"]==signature]
    cal=Calendar(p,schema,frame,r.costs,opt,0.)
    parallel,reason=window(r,p,scope,due,opt)
    leg=cal.move(*due)+cal.shot if parallel else 0.
    quote=estimate(rows,preferred,leg,opt,parallel=parallel)
    quote.update(preferred=preferred,sites=due,estimator="released-pair",
                 overlap_possible=parallel,overlap_reason=reason)
    alt=replace(p,combine_follow=not p.combine_follow)
    if quote["selected"]!=preferred:
        for key,plan in (("reference",p),("proof",alt)):
            paths={plan.route(facts,w,work.delayed) for w in plan.active_bits(facts)}
            target={(due,)} if plan.combine_follow else {((due[0],),(due[1],))}
            if paths!=target:
                quote.update(selected=preferred,why="different-remaining-jobs")
                break
            proof=reserve(paths,frame,r.flight.goals,opt,until=end)
            quote[key]=proof
            if not proof["ok"]:
                quote.update(selected=preferred,why="joint-limit")
                break
        if not parallel and window(r,p,scope,due,opt)!=(parallel,reason):
            quote.update(selected=preferred,why="overlap-changed")
        live=work.frame()
        if (not work.valid() or scope!=r.timing_scope or book.facts!=facts or frame.at!=live.at
                or live.sends!=frame.sends or live.motion!=frame.motion or live.seconds<frame.seconds
                or not all(book.permits(k) and r.may_capture(k) for k in due)):
            quote.update(selected=preferred,why="state-moved")
    quote.update(compute_s=perf_counter()-t)
    if perf_counter()>=end:
        quote.update(selected=preferred,why="calculation-limit")
    changed=quote["selected"]!=preferred
    if changed:
        work.plan=alt
    r.log("selection",stage="detail-grouping",step=loop.step+1,changed=changed,**quote)
