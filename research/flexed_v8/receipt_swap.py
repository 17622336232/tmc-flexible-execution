"""Reprice actual outstanding work at a *real* receipt from the reached stop.

Exchange one adjacent pair while a condition is unresolved. After release
compare all permitted permutations of independent on-site questions. The original
continuation is still available. A quote is neither a permission nor an
instruction to send an image. The next service must clear its own gates.
"""
from dataclasses import replace
from math import isfinite
from time import perf_counter

from .conditional_choice import Calendar, Prefix, post_write, reserve, role, reservation_basis, select, project
from .submission_cost import mean_credit, setup_ceiling
from .experience import Sample, windows


def overlap_interval(calendar,question,leg):
    """Lower/upper paired movement credit under pressure on a future call.

    Never allocate a local submission time to an uninstrumented service.
    Its usable interval is anywhere from zero to its entire recorded length.
    If the service fails both complete-task prices are truncated, so it can
    never provide positive credit. The per-role envelopes avoid inventing
    an association between two unpaired model responses.
    """
    field=role(calendar.plan,calendar.schema,question)
    history=calendar.costs.prior.get("two_views",())
    opt=calendar.options
    rows=[r for r in history if r["field"]==field and r["n"]==len(question)]
    blocks={r["block"] for r in rows if r["status"]=="complete"}
    if len(blocks)<opt["min_rows"]:
        return None
    values={}
    samples=[]
    for i,r in enumerate(rows):
        key=str(i)
        samples.append(Sample(key,r["block"],r["duration"],tuple(r["outcome"]),r["status"]))
        if r["status"]!="complete":
            values[key]=(0.,0.,1.)
        else:
            s=post_write(r) if opt.get("require_write") else r["duration"]
            lower,upper=(0.,r["duration"]) if s is None else (s,s)
            values[key]=(min(leg,lower),min(leg,upper),0.)
    unlogged={str(i) for i,r in enumerate(rows) if opt.get("require_write")
              and r["status"]=="complete" and r.get("write_s") is None}
    logged=[r["write_s"] for r in rows if r["status"]=="complete" and post_write(r) is not None]
    upper=None
    if unlogged and opt.get("transfer_setup"):
        upper=setup_ceiling(calendar.costs.prior.get("one_image_transport",()),opt["min_rows"])
        if upper and logged and sum(logged)>len(logged)*upper["upper"]:
            # This role itself contradicts the transfer. Keep exact windows
            # and leave missing observations at their zero-credit endpoint.
            upper=None
    bounds=[]
    for group in windows(samples,n=opt["resamples"],minimum=opt["min_rows"]).values():
        lo,hi,loss=(sum(values[s.key][i] for s in group)/len(group) for i in range(3))
        # Preserve each measured window, also in pressure groups with
        # no missing data or repeated blocks. Only the unlogged subset
        # can receive credit from another skill. Keep failure mass at zero.
        missing=[s.duration for s in group if s.key in unlogged]
        measured=[rows[int(s.key)]["write_s"] for s in group if s.status=="complete"
                  and post_write(rows[int(s.key)]) is not None]
        if missing and upper and sum(measured)<=len(measured)*upper["upper"]:
            credit=mean_credit(missing,leg,upper)*len(missing)/len(group)
            lo+=credit
        if not 0.<=lo<=hi+1e-10 or not isfinite(hi):
            return None
        bounds.append((min(lo,hi),hi,loss))
    if not bounds:
        return None
    return dict(low=min(v[0] for v in bounds),high=max(v[1] for v in bounds),
                loss=max(v[2] for v in bounds),blocks=len(blocks),transfer=upper,
                written=sum(post_write(v) is not None for v in rows))


def paired_outcomes(plan,schema,costs,opt,here,measures):
    """Average already-certified paths by the next question's released sign.

    Deeper, unobserved decisions keep their least favorable cost. Timing
    credits below are separate marginal extrema; summing their lower
    bounds does not assume independent clocks and signs.
    """
    field=role(plan,schema,(here,))
    samples=[Sample(str(i),r["block"],r["duration"],tuple(r["outcome"]),r["status"])
             for i,r in enumerate(costs.prior["two_views"]) if r["field"]==field and r["n"]==1]
    groups=windows(samples,n=opt["resamples"],minimum=opt["min_rows"])
    scores={}
    for k,g in groups.items():
        values=[]
        for sample in g:
            sign=project(plan,schema,(here,),field,sample)
            valid=[v for v in measures if sign is None or sign==(v["released"],)]
            if not valid:
                return None
            # If this response never arrives, both costs run to the cap.
            # Retain possible losses even on that mass for conservatism.
            value=min(x["gain_s"] for x in valid)
            values.append(value if sample.status=="complete" else min(0.,value))
        scores[k]=sum(values)/len(g)
    return scores


def forecast(plan,facts,frame,schema,costs,opt,due,upper,until):
    """Do not count a second leg which the actual policy wouldn't authorize.

    Charge a full decision and a dispatch poll before forecasting a usable
    window. The first image has NOT been sent yet. A second, actual check
    including pose, available attempts, expiration and local write is
    mandatory before the next motion.
    """
    age=opt["compute_ms"]*.001+.005
    job=role(plan,schema,(frame.at,))
    if reservation_basis(costs.prior.get("two_views",()),job,1,opt):
        if not upper:
            return dict(credit=0.,why="no-setup-clock")
        age+=upper["upper"]
    proxy=replace(frame,seconds=frame.seconds-age)
    proposal=select(plan,facts,False,proxy,schema,costs,opt,age,due,until=until)
    ok=proposal["selected"]=="G" and proposal.get("target")==due[0]
    return dict(credit=proposal["scores"]["G"]["gain_s"] if ok else 0.,age=age,
                selected=proposal["selected"],why=proposal["why"],blocks=proposal.get("blocks",0))


def exchange(plan,facts,frame,schema,costs,opt,*,held,until):
    """Respect the due check, then try doing ONE current job just before it.

    Every compatible world must have the very same questions, widths,
    sources and tail after the swapped pair. No rearrangement in a search,
    an all-row barrier, a batch, or after another deferral.
    """
    here=frame.at
    result=dict(selected="direct",at=here,retained=held)
    def finish(reason):
        result.update(why=reason)
        if perf_counter()>=until:
            result.update(selected="direct",why="calculation-limit")
        return result
    if (frame.pending or not plan.advance or not plan.finish or not plan.delay
            or opt.get("disable_defer") or opt.get("disable_forward")
            or opt.get("disable_experience") or plan.named or plan.collective
            or plan.batch or plan.combine_follow or here not in plan.order
            or here in facts or plan.next(facts,True)!=(here,) or not costs.shots):
        return finish("scope")
    due=plan.next(facts,False)
    if len(due)!=1 or due[0] not in plan.follow:
        return finish("no-released-follow-up")
    changed=replace(plan,priority=here)
    paths=set()
    for w in plan.active_bits(facts):
        old=plan.route(facts,w,False)
        new=changed.route(facts,w,False)
        if old[:2]!=(due,(here,)) or new!=((here,),due)+old[2:]:
            return finish("different-remaining-requirements")
        paths.add((old,new,w[here]))
    if not paths or perf_counter()>=until:
        return finish("no-feasible-pair")
    # The currently held image (if any) has been checked for use. For the
    # resource proof still budget a fresh shot and a full walk in both
    # branches. Only one service can be pending. Check dispatch, a missing
    # result and return, and the alternative's guaranteed next leg.
    slack=opt["compute_ms"]*.001
    earliest=replace(frame,seconds=frame.seconds-slack)
    terms={p for p,_,_ in paths}
    direct=reserve(terms,earliest,costs.goals,opt,approach_first=True,until=until)
    alt=reserve({q for _,q,_ in paths},earliest,costs.goals,opt,until=until)
    pending=replace(earliest,pending=True,seconds=earliest.seconds-opt["photo_bound"]-opt["check_bound"])
    guard=reserve({q for _,q,_ in paths},pending,costs.goals,opt,Prefix("G",due),until=until)
    result.update(due=due[0],branches=len(paths),proof=alt,forward=guard,reference=direct)
    if not (direct["ok"] and alt["ok"] and guard["ok"]):
        return finish("joint-reserve")
    cal=Calendar(plan,schema,frame,costs,opt,0.)
    extra=cal.move(here,due[0])+cal.shot
    former=cal.move(due[0],here)+cal.shot
    at_here=overlap_interval(cal,(here,),extra)
    at_due=overlap_interval(cal,due,former)
    if not at_here or not at_due:
        return finish("missing-clock")
    # When the local exposure is already retained, the standing continuation
    # keeps it private at the other location. Both of its requests are
    # serialized by the occupied buffer. Otherwise allow the reference its
    # full estimated next wait, as well as any certain second successor.
    possible=forecast(changed,facts,pending,schema,costs,opt,due,at_here["transfer"],until)
    # Use only a re-confirmable *forecast*. The no-launch outcome remains
    # explicit in every quote. It never earns overlap on replay or online.
    first=max(0.,min(at_here["low"],possible["credit"])-.005-slack)
    result.update(projected=possible)
    debit=0. if held else at_due["high"]
    saved=frozenset((here,)) if held else frozenset()
    links=cal.guaranteed(terms)
    estimates=[]
    for old,new,sign in sorted(paths):
        original=cal.tail(here,saved,old)
        changed_cost=cal.tail(here,saved,new)
        extra_wait=0. if held else cal.transferable(due[0],saved,old[1:],links)
        base=original-changed_cost
        if (cal.extrapolated or max(original,changed_cost)>earliest.seconds
                or not isfinite(base)):
            return finish("unpriced-or-clipped")
        # Shared questions use paired service failures. Stress against the
        # union of outages without diluting any possible time loss.
        loss=min(1.,at_here["loss"]+at_due["loss"]+cal.exposure_risk(old[2:]))
        value=base+first-debit-extra_wait
        estimates.append(dict(released=sign,base_s=base,exposed_s=extra_wait,
                              gain_s=min(value,(1.-loss)*value)))
    blends=paired_outcomes(plan,schema,costs,opt,here,estimates)
    if not blends:
        return finish("different-return-support")
    gain=min(blends.values())-2*slack
    result["pressure"]=blends
    no_launch=min(x["base_s"]-debit-x["exposed_s"] for x in estimates)-2*slack
    # Services are priced by (field, width) on ordinary on-site reads.
    # Do not extrapolate an error rate from on-site to historical reads.
    # Timing for a held source remains a diagnostic until both shapes
    # have support. Identical field names alone cannot establish this.
    delta=1. if held else 0.
    result.update(gain_s=gain,risk_delta=delta,margin=opt["margin"],local_clock=at_here,
                  worst_path_no_launch_s=no_launch,all_paths_overlap_s=max(0.,opt["margin"]-no_launch),
                  risk_basis="unmatched-remote" if held else "paired-roles",
                  other_clock=at_due,credited_s=first,debited_s=debit,prices=estimates)
    if delta>0:
        return finish("different-camera-context")
    if gain>opt["margin"]:
        result.update(selected="here-first")
        return finish("same-work-paired-cost")
    return finish("preserve")

def future_window(plan,facts,later,frame,schema,costs,opt,order,cal,until):
    """First inter-question window of an already authorized on-site suffix.

    Project the real guard at the next question. Use no future answer, no
    shutter that has not yet succeeded, and no time observed after this
    decision. A clock lacking a supported age origin earns no credit.
    The live controller must still reconfirm every physical step.
    """
    from .paired_choice import steps
    result=dict(credit_s=0.,why="not-supported")
    a,b=order[:2]
    if not opt.get("require_write") or perf_counter()>=until:
        return result
    bound=opt["compute_ms"]*.001
    age=bound+.005
    hops=steps(costs.goals,frame.at,a)
    price=hops*opt["move_bound"]
    elapsed=price+opt["photo_bound"]+(hops+2)*opt["check_bound"]+bound+age
    # A service reservation for the next question has not been spent.
    # reserve() separately charges its full duration and future repairs.
    pending=replace(frame,at=a,pending=True,motion=frame.motion-price,seconds=frame.seconds-elapsed)
    if pending.seconds<=0. or pending.motion<=0. or pending.sends<=0:
        return result
    current=role(plan,schema,(a,))
    if reservation_basis(costs.prior.get("two_views",()),current,1,opt):
        return result
    exposure=overlap_interval(cal,(a,),cal.move(a,b)+cal.shot)
    if not exposure or exposure["low"]<=age:
        return result
    scheduled=replace(plan,follow=order+tuple(k for k in plan.follow if k not in order))
    q=select(scheduled,facts,later,pending,schema,costs,opt,age,order,until=until)
    key=q["selected"]
    result.update(why=q["why"],selected=key,origin=a,target=b,age=age)
    if (not key.startswith("G") or q.get("target")!=b or not q.get("proof",{}).get("ok")
            or q.get("blocks",0)<opt["min_rows"] or perf_counter()>=until):
        return result
    quote=q["scores"][key]
    if quote.get("risk_delta",1.)>0 or not quote.get("accepted"):
        return result
    result.update(credit_s=max(0.,min(exposure["low"]-age,quote["gain_s"])-bound),
                  service_blocks=exposure["blocks"],gain_s=quote["gain_s"])
    return result


def order_released(plan,facts,later,frame,schema,costs,opt,*,ready,until,arrived=None,held=False,
                   retired=None):
    """Choose the next stop only after a measured release, without any live job.

    A bit here is an acceptance in the evidence ledger, never a guessed
    branch. Include the incumbent's future wait overlap, but credit the new
    order with no future concurrent work. Each future departure still needs
    an independent live permission and resource check.
    """
    from itertools import permutations
    from .dual_sensor import opposite
    result=dict(selected="hold-order",at=frame.at,candidates=0,feasible=0)
    local=bool(opt.get("arrival_exchange") and arrived and arrived==frame.at and
               arrived in ready and arrived not in facts and arrived in plan.follow)
    flexible=opt.get("release_geometry") is True
    dropped=bool(flexible and not arrived and not held and retired and retired==frame.at
                 and retired in plan.follow and retired not in ready and retired not in facts
                 and facts.get(opposite(retired)) is False)
    if dropped:
        result.update(retired=retired)
    if local:
        result.update(arrived=arrived,shutter_paid=held)
    def finish(reason):
        result["why"]=reason
        if perf_counter()>=until:
            result.update(selected="hold-order",why="calculation-limit")
        if result["selected"]=="hold-order" and "before" in result:
            result["order"]=result["before"]
        return result
    if opt.get("keep_released_order"):
        return finish("fixed-after-release")
    if (not opt.get("schedule_released") or not plan.follow_open or not plan.advance
            or not plan.finish or not plan.delay or plan.named
            or plan.combine_follow and not (flexible and plan.follow_implicit and opt.get("typed_camera"))
            or frame.pending or opt.get("disable_defer") or opt.get("disable_experience")
            or (opt.get("disable_forward") and not flexible
                and not opt.get("independent_serial_order")) or not costs.shots
            or frame.at not in facts and not local and not dropped or retired and not dropped
            or (held or arrived) and not local
            or frame.at not in costs.goals or "H" not in costs.goals
            or len(plan.order)!=len(set(plan.order)) or len(plan.follow)!=len(set(plan.follow))
            or set(plan.order)!={opposite(k) for k in plan.follow}
            or any(type(facts.get(k)) is not bool for k in plan.order)
            or plan.priority and plan.priority not in facts
            or plan.immediate_follow and plan.immediate_follow not in facts):
        return finish("scope")
    due=tuple(k for k in plan.follow if facts[opposite(k)] is True and k not in facts)
    result.update(before=due,order=due)
    if local and due and due[0]==arrived and not flexible:
        return finish("already-first")
    if (not 2<=len(due)<=4 or len(ready)!=len(due) or set(ready)!=set(due)
            or not set(due)<=set(costs.goals)
            or len({role(plan,schema,(k,)) for k in due})!=1):
        return finish("different-remaining-requirements")
    # An independent ledger and the actual conditional continuation must
    # agree. Never change the proposed question partition here.
    expected=(due,) if plan.combine_follow else tuple((k,) for k in due)
    worlds=list(plan.active_bits(facts))
    if not worlds or any(plan.route(facts,w,later)!=expected for w in worlds):
        return finish("not-independent")
    if plan.combine_follow:
        from .conditional_choice import unsupported_follow
        missing=unsupported_follow(plan,[expected],schema,costs,opt)
        if missing:
            result.update(unpriced_follow=missing)
            return finish("unmeasured-follow-contract")
    slack=opt["compute_ms"]*.001
    entry=replace(frame,seconds=frame.seconds-slack)
    bounds={}
    def check(route):
        return reserve({route},entry,costs.goals,opt,approach_first=True,legs=bounds,until=until)
    base=check(expected)
    result.update(reference=base)
    if not base["ok"]:
        return finish("reference-reserve")
    cal=Calendar(plan,schema,frame,costs,opt,0.)
    if plan.combine_follow:
        return collect_released(plan,facts,later,worlds,cal,check,due,local,arrived,held,until,
                                result,finish)
    # Only the new post-flight cases need a new return stress. A
    # confirmed unmodified pose already has its own calibrated estimate.
    changed_origin=dropped or local and due[0]==arrived
    # If the confirmed current image could be saved for the very next
    # question, the incumbent does not owe a physical return to that pose.
    # Its held remote service has its own unshared window. Keep the
    # incumbent in that case, rather than tilting the comparison.
    if local and held and due[1]==arrived:
        return finish("incumbent-can-reuse")
    # Both sides can use the same arrival exposure at the first site.
    locked=frozenset((arrived,)) if local and held and due[0]==arrived else frozenset()
    nominal=cal.tail(frame.at,locked,expected)
    if cal.extrapolated or not isfinite(nominal) or nominal>=entry.seconds:
        return finish("unpriced-or-clipped")
    # A full service overlap ceiling is debited for each inter-question
    # leg of the unchanged order. The final trip home requires a receipt.
    intervals=[]
    for a,b in zip(due,due[1:]):
        if perf_counter()>=until:
            return finish("calculation-limit")
        clock=overlap_interval(cal,(a,),cal.move(a,b)+cal.shot)
        if not clock:
            return finish("missing-history")
        intervals.append(clock)
    debit=0. if opt.get("disable_forward") else sum(x["high"] for x in intervals)
    loss=min(1.,len(due)*max(x["loss"] for x in intervals))
    result.update(original_s=nominal,debited_s=debit,loss=loss,risk_delta=0.,
                  risk_basis="same-field-width-and-on-site-questions",
                  blocks=min(x["blocks"] for x in intervals),margin=opt["margin"])
    untouched=tuple(k for k in plan.follow if k not in due)
    best=None
    for order in permutations(due):
        if perf_counter()>=until:
            return finish("calculation-limit")
        if order==due or local and order[0]!=arrived:
            continue
        result["candidates"]+=1
        alt=replace(plan,follow=order+untouched)
        route=tuple((k,) for k in order)
        if any(alt.route(facts,w,later)!=route for w in worlds):
            continue
        proof=check(route)
        if not proof["ok"]:
            continue
        result["feasible"]+=1
        price=cal.tail(frame.at,frozenset((arrived,)) if local and held else frozenset(),route)
        if cal.extrapolated or not isfinite(price) or price>=entry.seconds:
            continue
        # Same multiset of on-site roles. Stress all of their historical
        # failure mass together. A shared failure earns no positive gain.
        delta=nominal-price-debit
        if changed_origin and order[-1]!=due[-1]:
            from .phase_history import home_stress
            delta-=home_stress(costs,due[-1],order[-1],opt["min_rows"])
        gain=min(delta,(1.-loss)*delta)-slack
        if best is None or gain>best["gain_s"]:
            best=dict(proposed=order,gain_s=gain,alternative_s=price,proof=proof)
    if not best:
        return finish("no-legal-alternative")
    if (opt.get("forecast_released") and best["gain_s"]<=opt["margin"]
            and nominal-best["alternative_s"]>opt["margin"]+slack):
        # Only extend the cheapest certified contender. A common missing
        # service earns zero benefit on both routes. With neither waiting
        # opportunity, the proposed serial schedule must still be better.
        outlook=future_window(plan,facts,later,entry,schema,costs,opt,best["proposed"],cal,until)
        credit=min(debit,outlook["credit_s"])
        net=nominal-best["alternative_s"]-debit+credit
        if changed_origin and best["proposed"][-1]!=due[-1]:
            from .phase_history import home_stress
            net-=home_stress(costs,due[-1],best["proposed"][-1],opt["min_rows"])
        result.update(projected=outlook,credit_s=credit,without_credit_s=best["gain_s"])
        best["gain_s"]=min(net,net*(1.-loss))-slack
    result.update(best)
    if best["gain_s"]<=opt["margin"]:
        return finish("preserve")
    result.update(selected="reorder",order=best["proposed"])
    return finish("same-released-work")


def collect_released(plan,facts,later,worlds,cal,check,due,local,arrived,held,until,result,finish):
    """Fill an *unspecified* acquisition order for one already authorized job.

    No new service or service credit. The exact same question fields and
    evidence order are preserved separately. Charge the full bounded
    service in both reserves and never trade a worse approach for an
    estimated faster return. A final failure still gets the full horizon.
    """
    from itertools import permutations
    from .phase_history import home_stress
    opt=cal.options
    def clocks(order):
        loc=cal.frame.at
        t=0.
        for i,k in enumerate(order):
            t+=cal.move(loc,k)
            if i or not (held and loc==arrived==k):
                t+=cal.shot
            loc=k
        return t,cal.move(loc,"H")
    motion,home=clocks(due)
    original=motion+home
    slack=opt["compute_ms"]*.001
    if not isfinite(original) or original+opt["service_bound"]+slack>=cal.frame.seconds:
        return finish("unpriced-or-clipped")
    result.update(original_s=original,debited_s=0.,question_order=due,margin=opt["margin"],
                  risk_basis="unchanged-planned-group-conditional-on-measurement",
                  service_credit_s=0.,conditional_on_acceptance=True)
    rest=tuple(k for k in plan.follow if k not in due)
    best=None
    for order in permutations(due):
        if perf_counter()>=until:
            return finish("calculation-limit")
        if order==due or local and order[0]!=arrived:
            continue
        result["candidates"]+=1
        alt=replace(plan,follow=order+rest)
        if any(alt.route(facts,w,later)!=(order,) for w in worlds):
            continue
        proof=check((order,))
        if not proof["ok"]:
            continue
        result["feasible"]+=1
        walk,back=clocks(order)
        stress=home_stress(cal.costs,due[-1],order[-1],opt["min_rows"])
        # No earnings from an earlier final answer, a shorter service
        # or from an unsupported change to the home origin alone.
        saving=min(motion-walk,original-walk-back-stress)-slack
        if isfinite(saving) and (best is None or saving>best["gain_s"]):
            best=dict(proposed=order,gain_s=saving,alternative_s=walk+back,
                      stressed_return_s=stress,proof=proof)
    if not best:
        return finish("no-legal-alternative")
    result.update(best)
    if best["gain_s"]<=opt["margin"]:
        return finish("preserve")
    result.update(selected="reorder",order=best["proposed"])
    return finish("implicit-acquisition-order")

def alternate_reserve(plan,frame,goals,opt,*,until):
    """Fill an omitted follow-up order when its initial default is infeasible.

    No early visit is issued or credited. Compare a *single* causal order
    against every still compatible tie set, including all ties together.
    Protect every survey, terminal condition and recovery in the old scope.
    """
    from itertools import permutations
    from .dual_sensor import opposite
    if (frame.pending or not plan.order or frame.at!=plan.order[0] or not plan.follow_open
            or not plan.collective or not plan.delay or not plan.finish or plan.named
            or plan.priority or plan.immediate_follow or plan.combine_follow
            or not 2<=len(plan.follow)<=4 or len(set(plan.follow))!=len(plan.follow)
            or len(plan.order)!=len(plan.follow) or not set(plan.order+plan.follow)<=set(goals)
            or set(plan.order)!={opposite(k) for k in plan.follow}
            or opt.get("disable_defer")):
        return None
    entry=replace(frame,seconds=frame.seconds-opt["compute_ms"]*.001)
    cases=[(world,plan.route({},world,False)) for world in plan.active_bits({})]
    if not cases:
        return None
    edges={}
    best=None
    considered=passed=0
    for order in permutations(sorted(plan.follow)):
        if order==plan.follow:
            continue
        if perf_counter()>=until:
            return None
        variant=replace(plan,follow=order)
        alternate=[]
        for world,original in cases:
            route=variant.route({},world,False)
            if (not route or route[0]!=original[0] or sorted(route)!=sorted(original)
                    or tuple(k for g in route for k in g if k in plan.order)!=plan.order):
                return None
            alternate.append(route)
        considered+=1
        proof=reserve(set(alternate),entry,goals,opt,until=until,legs=edges)
        if proof["ok"]:
            passed+=1
            rank=(proof["seconds"],proof["motion"],proof["sends"],order)
            if best is None or rank<best[0]:
                best=rank,proof
    if not best or perf_counter()>=until:
        return None
    rank,proof=best
    return dict(order=rank[-1],proof=proof,considered=considered,admissible=passed,
                original=plan.follow,branches=len(cases))
