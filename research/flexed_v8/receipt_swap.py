"""Reprice one adjacent pair at a *real* receipt from the reached stop.

Only the first two independent questions can exchange places. The original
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
