"""One additional conditional exposure after a *real* first shutter.

This extension never supplies an image, release bit or model reply. A
stored source is private until checked by the ordinary evidence receiver.
The single-slot dispatcher retains its departure and freshness checks.
"""
from dataclasses import replace
from itertools import combinations
from time import perf_counter

from .conditional_choice import (Calendar,Prefix,SurveyVisit,project,reserve,role,support)
from .dual_sensor import opposite
from .scalar_read import shape,enabled


def ordered_handoff(work,at,task):
    """Keep a private photo through the next, independently due single read.

    There is NO proposed change of the declared order. Only after the
    actual receipt, and only if both are authorized, may the later item
    be carried. It is never attached to the intervening question.
    """
    start=perf_counter()
    robot,book,p=work.robot,work.book,work.plan
    loop=work.loop
    opt=loop.options
    stop=start+opt["compute_ms"]*.001
    binding=robot.timing_scope
    if (not work.saved or not at or at!=robot.active() or not binding or
            binding!=work.bound_scope or not binding.parallel or not binding.defer
            or not binding.applies(task,robot) or task!=work.bound_task
            or not work.valid() or loop.method!="flexed" or not p
            or work.historical or work.attached_group or work.question_order or loop.releases
            or p.batch or p.named or p.collective or p.combine_follow or p.priority or p.immediate_follow
            or not p.finish or not p.advance or not p.delay or not work.delayed
            or work.group!=p.order[-1:] or at not in p.follow
            or not set(p.order)<=set(book.facts)):
        return False
    source,item=work.saved
    old=source.site
    if (old!=opposite(work.group[0]) or old==at or old not in p.follow
            or book.facts.get(opposite(old)) is not True
            or book.facts.get(opposite(at)) is not True
            or not source.check(robot,item,for_read=True)):
        return False
    known=dict(book.facts)
    due=tuple(k for k in p.follow if known.get(opposite(k)) is True and k not in known)
    if (due[:2]!=(at,old) or {v.name for v in book.outstanding}!=set(due)
            or not all(book.permits(k) and robot.may_capture(k) for k in due)):
        return False
    if loop.held and loop.held[0].get("key")!=at:
        return False
    paths={p.route(known,w,work.delayed) for w in p.active_bits(known)}
    if paths!={tuple((k,) for k in due)}:
        return False
    frame=work.frame()
    proofs={name:reserve(paths,frame,robot.flight.goals,opt,stored=available,until=stop)
            for name,available in (("fallback",()),("use",(old,)))}
    current=work.frame()
    if (not all(v.get("ok") and v["seconds"]<=current.seconds for v in proofs.values())
            or current.motion!=frame.motion or current.at!=at or frame.at!=at
            or current.sends!=frame.sends or current.repair_available!=frame.repair_available
            or known!=book.facts or not work.valid() or work.plan!=p or work.saved!=(source,item)
            or not source.check(robot,item,for_read=True)
            or not binding.applies(task,robot) or perf_counter()>=stop):
        return False
    work.second_receipt=old,at,at,source.token
    robot.log("selection",stage="resume-photo",step=loop.step,selected="keep",
           why="released-after-fixed-job",site=old,landing=at,at=at,proofs=proofs,
           compute_s=perf_counter()-start)
    return True


def opportunity(plan,frame,facts,later,schema,options,allowed,stored):
    if (not all(options.get(k) for k in ("observation_reduction","second_visit",
            "typed_guards","relation_binding","require_write","guarded_departure","typed_camera",
            "independent_follow"))
            or any(options.get(k) for k in ("disable_defer","disable_material","disable_second_leg",
                       "disable_advance","movement_only"))
            or facts or not frame.pending or stored!=(frame.at,) or not frame.at.startswith("D")
            or not getattr(schema,"precollect",False) or not plan.gated or not plan.follow_open
            or not plan.batch or plan.next(facts,later)!=plan.order or plan.combine_follow
            or not plan.finish or not plan.delay or not plan.advance or plan.named or plan.collective
            or plan.follow[:1]!=stored or len(plan.order)!=4
            or set(plan.follow)!={opposite(k) for k in plan.order}):
        return ()
    return tuple(k for k in plan.follow[1:] if k in allowed)


def continuation(due,old,at,*,retain=True):
    """Reorder only released, independent, singleton obligations.

    If the new pose was disqualified, there must be another *real* job
    to accept a new photo. Otherwise reacquire at the first site. A
    prior picture is never a replacement for a current observation.
    """
    if len(set(due))!=len(due) or old==at:
        raise ValueError("Non-unique visit")
    others=tuple(k for k in due if k not in (old,at))
    leading=(at,) if at in due else ()
    here=(old,) if old in due else ()
    if retain and here and (others or leading):
        actual=leading+others
        return (actual[0],old)+actual[1:],True
    return leading+here+others,False


def prove(plan,frame,costs,opt,site,later,until,edges):
    """Cover success and loss of custody, including an in-transit reply."""
    old=frame.at
    visits=(site,) if site else ()
    action=SurveyVisit("P",visits,later) if site else Prefix("W",(),later)
    back=plan.order[-1]
    paths=set()
    with_source=set()
    for world in plan.active_bits({}):
        if perf_counter()>=until:
            return dict(ok=False,reason="calculation-limit")
        jobs=plan.route({},world,later)
        if jobs[0]!=plan.order or any(len(q)!=1 for q in jobs[1:]):
            return dict(ok=False,reason="changed-roles")
        due=tuple(q[0] for q in jobs[1:])
        if not site:
            paths.add(jobs)
            continue
        for keep in (True,False):
            actual,carry=continuation(due,old,site,retain=keep)
            path=jobs[:1]+tuple((k,) for k in actual)
            paths.add(path)
            if carry:
                with_source.add(path)
    def envelope(routes,stored):
        return reserve(routes,frame,costs.goals,opt,action,stored=stored,
                       historical=True,restore_at=back,until=until,legs=edges)
    full=envelope(paths,())
    if not full["ok"] or not with_source:
        return full
    lean=envelope(with_source,(old,))
    if not lean["ok"]:
        return lean
    # Skipping the return to the first pose can itself require an indirect
    # next trip. Bound both physical suffixes, never just the shorter one.
    return dict(full,**{k:max(full[k],lean[k]) for k in
                   ("seconds","motion","sends","recovery_motion")},cached_paths=len(with_source),
                   direct_paths=len(paths),reacquire_s=full["seconds"],retained_s=lean["seconds"])


def signed_panels(schema,opt,costs):
    if not (getattr(schema,"precollect",False) and opt.get("typed_camera")
            and opt.get("scalar_camera") and opt.get("guarded_departure")):
        return ()
    contract=shape(schema,schema.second)
    if (contract not in (opt.get("scalar_shapes") or ())
            or costs.prior.get("camera_shapes",{}).get(schema.second)!=contract):
        return ()
    from .paired_support import supported
    panels=[r for r in costs.prior.get("detail_pairs",()) if r.get("shape")==contract]
    if (any(v.get("field")!=schema.second for v in panels) or
            contract not in supported(dict(series=[],detail=panels),opt["min_rows"],
                                      min(45.,opt["service_bound"]))):
        return ()
    return tuple(panels)


def service_known(schema,opt,costs):
    return bool(signed_panels(schema,opt,costs))


def active_camera(robot,signature):
    """The configured name alone cannot certify the current instrument."""
    sensor=robot.ledger.schema
    scope=getattr(robot,"timing_scope",None)
    return bool(scope and scope.defer and scope.parallel and scope.independent_follow
                and getattr(sensor,"precollect",False) and robot.inspection==sensor
                and enabled(robot,sensor.second) and shape(sensor,sensor.second)==signature)


def follow_clocks(cal):
    """Use the same future read clock for both suffixes.

    Every observed upload and its duration stay paired. No movement
    before submission. A fixed slow-service stress remains available.
    """
    key="historical-window"
    if key not in cal.surfaces:
        from statistics import median
        panels=signed_panels(cal.schema,cal.options,cal.costs)
        if not panels:
            raise ValueError("Unsupported historical detail role")
        rows=[(j["duration"],j["duration"]-j["write_s"])
              for v in panels for j in v["each"]]
        cal.surfaces[key]=(median(t for t,u in rows),median(u for t,u in rows),max(u for t,u in rows))
    return cal.surfaces[key]


def costs_after(cal,due,site,left,*,carry=True,window=None):
    """Fixed residual program including the single question slot and home.

    Charge every service on the changed suffix. Give the incumbent all
    possible subsequent one-leg overlaps, and the alternative none.
    Never launch an exposure once its condition has been rejected.
    """
    old=cal.frame.at
    t=0.
    stored={old}
    pose=old
    if site:
        pose=site
        t=cal.move(old,site)
        if t<left:
            t+=cal.shot
            stored.add(site)
        due,reuse=continuation(due,old,site,retain=carry is not False)
        if not reuse or carry is None:
            stored.discard(old)
    price=max(left,t)
    for j,goal in enumerate(due):
        trip=0.
        if goal not in stored:
            trip=cal.move(pose,goal)+cal.shot
            pose=goal
        if not site and j:
            overlap=cal.service((due[j-1],)) if window is None else window
            trip=max(0.,trip-overlap)
        price+=trip+cal.service((goal,))
    return price+cal.move(pose,"H")


def difference(cal,site,sample,field):
    plan=cal.plan
    remaining=max(0.,sample.duration-cal.age)
    if sample.status!="complete":
        # A bad return can force a retreat to the original point of
        # dispatch. Count the extra movement, never an optimistic speedup.
        home=plan.order[-1]
        penalty=cal.move(cal.frame.at,site)+cal.shot+cal.move(site,home)
        return -max(0.,penalty-cal.move(cal.frame.at,home)),0.
    release=project(plan,cal.schema,plan.order,field,sample)
    if release is None:
        return None
    def gain(yes):
        due=tuple(k for k in plan.follow if opposite(k) in yes)
        # On a fixed primary question and pose, the residual wait
        # affects the physical suffix only at the next shutter boundary.
        # Share that suffix, never a decision, probability or deadline.
        arrival=cal.move(cal.frame.at,site)
        clicked=arrival<remaining
        spent=arrival+(cal.shot if clicked else 0.)
        debit=max(0.,spent-remaining)
        key=("second-suffix",site,due,clicked)
        if key in cal.surfaces:
            delta,shared=cal.surfaces[key]
            amount=delta-debit
            return min(amount,(1.-shared)*amount)
        window=None
        if cal.options.get("paired_follow_window"):
            _,_,maximum=follow_clocks(cal)
            # The two programs have the same number of identical reads,
            # all of which were verified and reserved at the full bound.
            # Durations cancel; remaining windows do not. Debit the best
            # overlap the incumbent could have on any observed clock.
            window=maximum
        a=costs_after(cal,due,None,remaining,window=window)
        b=costs_after(cal,due,site,remaining)
        # A fallback can precede or follow the selection of the new order.
        # Bound both prices without inventing a frequency for lost custody.
        b=max(b,costs_after(cal,due,site,remaining,carry=False),
              costs_after(cal,due,site,remaining,carry=None))
        shared=cal.exposure_risk(tuple((k,) for k in due))
        cal.surfaces[key]=(a-b+debit,shared)
        return min(a-b,(1.-shared)*(a-b))
    value=gain({k for k,v in zip(plan.order,release) if v})
    peers=[gain(x) for x in combinations(plan.order,sum(release))]
    return value,sum(peers)/len(peers)


def quote(plan,frame,schema,costs,opt,later,age,sites,until):
    """Price only past panels that are still in flight at this age."""
    edges={}
    result=dict(selected="W",elapsed=age,delayed=later,alternatives=list(sites),
                scores={},checks={},second_visit=True)
    def finish(reason):
        result.update(why=reason)
        return result
    if not sites:
        return finish("no-second-visit")
    for site in ("",)+tuple(sites):
        proof=prove(plan,frame,costs,opt,site,later,until,edges)
        result["checks"][site or "W"]=proof
        if not site and not proof["ok"]:
            return finish("no-certified-reference")
    if not service_known(schema,opt,costs):
        return finish("unmatched-stored-read")
    for name in sites:
        result["checks"][name]["saved_camera"]=shape(schema,schema.second)
    if opt.get("disable_experience"):
        return finish("prediction-off")
    field=role(plan,schema,plan.order)
    groups,diag=support(plan,{},plan.order,field,costs.prior.get("two_views",()),age,opt)
    result.update(diag)
    if not groups or diag["age_from"]!="local-write":
        return finish("unknown-residual")
    cal=Calendar(plan,schema,frame,costs,dict(opt,strict_tail_support=True),age,(frame.at,))
    if opt.get("paired_follow_window"):
        median_s,typical,window=follow_clocks(cal)
        result.update(follow_clock_s=median_s,ordinary_remaining_s=typical,max_remaining_s=window)
    winners=[]
    for site in sites:
        proof=result["checks"][site]
        if not proof["ok"]:
            continue
        results={}
        for sample in groups["empirical"]:
            if perf_counter()>=until:
                return finish("calculation-limit")
            pair=difference(cal,site,sample,field)
            if pair is None:
                return finish("unidentified-release")
            results[sample.key]=pair if sample.status=="complete" else (pair[0],pair[0])
        prices={}
        for k,rows in groups.items():
            for variant in (0,1):
                prices[k+("-permuted" if variant else "")]=sum(
                    s.weight*results[s.key][variant] for s in rows)/sum(s.weight for s in rows)
        value=min(prices.values())-2*opt["compute_ms"]*.001
        result["scores"][site]=dict(gain_s=value,empirical=prices["empirical"],
            permuted=prices["empirical-permuted"],worst=min(prices,key=prices.get))
        if value>opt["margin"]:
            winners.append((-value,site))
    if not winners:
        # A live request surviving the historical median is new evidence.
        # Use the ordinary single recheck, never a new call or a timer
        # inferred from the eventual response of the in-flight request.
        if opt.get("paired_follow_window") and diag.get("pivot") and age<diag["pivot"]:
            return finish("preserve")
        return finish("preserve-second")
    site=min(winners)[1]
    return dict(result,selected=SurveyVisit("P",(site,),later).label,visits=(site,),
                target=site,proof=result["checks"][site],why="supported-second-visit")


def handoff(work,at,task):
    """Recheck a real receipt and both physical suffixes before retaining.

    The next live observation can only be a newly released obligatory
    site. An unneeded current image is discarded before leaving that pose.
    The original historical-read path does all byte and receipt checks.
    """
    start=perf_counter()
    robot,book,p=work.robot,work.book,work.plan
    opt=work.loop.options
    src,item=work.saved
    old=src.site
    limit=start+opt["compute_ms"]*.001
    facts=dict(book.facts)
    def reject(reason):
        work.discard(reason)
        robot.log("selection",stage="resume-photo",step=work.loop.step,selected="ordinary",
                  why=reason,site=old,compute_s=perf_counter()-start)
    if (not at or at==old or at!=robot.active() or not p.follow_open or not p.delay
            or p.combine_follow or not p.gated or p.named or p.collective or work.historical
            or p.follow[:2]!=(at,old) or not set(p.order)<=set(facts)
            or not work.valid() or not robot.timing_scope.defer or not robot.timing_scope.independent_follow
            or not active_camera(robot,robot.costs.prior.get("camera_shapes",{}).get(book.schema.second))
            or not robot.timing_scope.applies(task,robot) or work.bound_task!=task
            or not src.check(robot,item,for_read=True)):
        return reject("not-a-released-saved-source")
    due=tuple(k for k in p.follow if facts.get(opposite(k)) is True and k not in facts)
    actual,reuse=continuation(due,old,at)
    if not reuse or len(due)<2:
        return reject("no-legal-landing-for-held-source")
    if (set(due)!={v.name for v in book.outstanding}
            or any(not book.permits(k) or not robot.may_capture(k) for k in due)):
        return reject("inconsistent-released-work")
    updated=replace(p,follow=actual+tuple(k for k in p.follow if k not in due))
    frame=work.frame()
    facts_paths={updated.route(facts,w,work.delayed) for w in updated.active_bits(facts)}
    if facts_paths!={tuple((k,) for k in actual)}:
        return reject("unconfirmed-remaining-order")
    checks={}
    for label,held in (("fallback",()),("use",(old,))):
        proof=reserve(facts_paths,frame,robot.flight.goals,opt,stored=held,until=limit,
                      approach_first=True)
        if not proof["ok"]:
            return reject("receipt-reserve")
        checks[label]=proof
    fresh=work.frame()
    if (fresh.at!=at or fresh.sends!=frame.sends or fresh.motion!=frame.motion
            or not work.valid() or work.plan!=p or work.book.facts!=facts
            or not src.check(robot,item,for_read=True)
            or any(v["seconds"]>=fresh.seconds for v in checks.values()) or perf_counter()>=limit):
        return reject("receipt-expired")
    work.plan=updated
    work.second_receipt=old,at,actual[0],src.token
    robot.log("selection",stage="resume-photo",step=work.loop.step,selected="keep",
              why="confirmed-next-job",site=old,landing=actual[0],at=at,proofs=checks,
              compute_s=perf_counter()-start)
