"""V8 partial-reference prices, only after whole-task permission and support.

The call signature matches the live first decision. A prefix cannot be
promoted to a full sample, a readout, a probability of success or a permit.
"""
from dataclasses import replace
from math import fsum,isfinite
from time import perf_counter

from research.flexed_v8 import panel_timing as pt
from research.flexed_v8.experience import Sample,Price
from scripts.flexed_v8_prefix_evidence import key,Cut
from scripts import flexed_v8_matched_programs as programs

prior_decision=programs.decide


def observed_cost(x,cut,bound,trigger):
    """Only a serial question in the common history contributes to this floor."""
    xs=x["observations"]
    if (not isinstance(cut,Cut) or not 0<=cut.count<=len(xs)<=4
            or cut.full!=(cut.count==len(xs)) or len(x["duration"])!=len(xs)
            or not xs or x["status"] not in ("unresolved","timeout")
            or x["values"] or xs[-1]["status"]!=x["status"]):
        raise ValueError("Unverified partial history")
    paid=0.
    for i,(obs,t) in enumerate(zip(xs,x["duration"])):
        if i>=cut.count:
            break
        if not (isfinite(t) and 0<t<=bound):
            raise ValueError("Unbounded observed service")
        paid+=t
        if obs["status"]!="complete":
            if i+1!=len(xs) or obs["outcome"]:
                raise ValueError("A failed request is not a measurement")
            break
        if len(obs["outcome"])!=1 or trigger(obs["outcome"][0]):
            break
    return paid


def partial_prices(paid,joint,budget,*,follow_exposure=False):
    """Model an interrupted, serial reference and an unknown moving suffix.

    No credit from an interruption. No report is assumed for a lost
    request even when another history would have finished the task.
    """
    if not (0<=paid<=budget and 0<joint<=budget and isfinite(budget)):
        raise ValueError("Invalid remaining interval")
    rho=Price(paid,budget,0.,1.)
    missing=Price.unknown(budget)
    group=missing if follow_exposure else Price(joint,max(paid,joint),0.,0.)
    return rho,missing,group


def witness(plan,schema,row,x,cut,opt):
    """An observed, complete primary stream is required *in this old block*.

    Reject even one inconsistent complete reading. Check only the common
    prefix. Never attach another camera's answer to the missing cells.
    """
    independent=[]
    for mode,width in (("each",4),("together",1)):
        for y in row[mode]:
            if not pt.typed(y) or y["status"]!="complete":
                continue
            if not pt.valid_shape(y,width,opt["service_bound"]):
                raise ValueError("Malformed comparison")
            if mode=="each":
                independent.append(tuple(y["values"]))
    if not independent or row["disagreement"] or len(set(independent))!=1:
        raise ValueError("No independent same-block assessment")
    xs=independent[0]
    for y in row["together"]:
        if pt.typed(y) and (y["status"]!="complete" or tuple(y["values"])!=xs):
            raise ValueError("Unresolved or incompatible group")
    if pt.releases(plan,schema,xs)!=0:
        raise ValueError("Unidentified follow-up risk after interruption")
    if x["status"]!="unresolved" or not cut.full:
        raise ValueError("Changed observation stream")
    for i,obs in enumerate(x["observations"][:-1]):
        if obs["status"]!="complete" or obs["outcome"]!=[xs[i]]:
            raise ValueError("Unmatched issued prefix")
    return observed_cost(x,cut,opt["service_bound"],schema.matches)


def arrays(plan,schema,raw,field,opt,cuts):
    clean=[]
    all_rows=[]
    partial=0
    for row in raw:
        if row["field"]!=field:
            continue
        good=[]
        debit=[]
        for x in row["each"]:
            if not pt.typed(x):
                continue
            if x["status"]=="complete":
                if not pt.valid_shape(x,4,opt["service_bound"]):
                    raise ValueError("Insufficient direct history")
                v=pt.direct_sample(x,plan,schema,opt)
                good.append(v)
                debit.append(v)
            else:
                signature=key(field,row["block"],x)
                if signature not in cuts:
                    raise ValueError("Missing issue certificate")
                floor=witness(plan,schema,row,x,cuts[signature],opt)
                debit.append(dict(x,paid_floor=floor))
                partial+=1
        clean.append(dict(row,each=good))
        all_rows.append(dict(row,each=debit))
    if not partial:
        raise ValueError("No interrupted reference to compare")
    return clean,all_rows,partial


def charges(plan,frame,schema,costs,opt,q,until):
    """Recompute move/delivery cost for every lawful release set."""
    pricing=dict(opt,strict_tail_support=True,support_groups=True) if opt.get("count_matched_tail") else opt
    cal=pt.Calendar(plan,schema,frame,costs,pricing,0.)
    change=q.get("sweep_check",{})
    sweep=plan
    if change.get("dominates"):
        if not change.get("proof",{}).get("ok") or not plan.follow_open:
            raise ValueError("Unproved sweep")
        sweep=replace(plan,follow=tuple(pt.opposite(k) for k in reversed(plan.order)))
    alt=replace(sweep,batch=True)
    by={}
    for world in plan.active_bits({}):
        if perf_counter()>=until:
            raise TimeoutError
        gain,risk=pt.policies(plan,sweep,alt,cal,world)
        n=sum(world[k] for k in plan.order)
        old=by.get(n,(gain,0.))
        by[n]=min(gain,old[0]),max(risk,old[1])
    if set(by)!=set(range(5)) or by[0][1]!=0 or abs(by[0][0])>1.e-7:
        raise ValueError("No empty-tail comparison")
    return by,sweep


def join_marginals(rows,minimum):
    """Every distinct layout has mass one on its respective side."""
    def side(k):
        out=[]
        for row in rows:
            values=[v for v in row[k] if pt.typed(v)]
            out.extend((row["block"],s,1./len(values)) for s in values)
        if len({b for b,x,w in out})<minimum:
            raise ValueError("Insufficient independent clocks")
        return out
    return [(a+"/"+b,x,y,u*v) for a,x,u in side("each") for b,y,v in side("together")]


def price(plan,frame,schema,costs,opt,q,strict,until,cuts):
    field=pt.group_kind(plan,schema)
    series,signal=programs.condition(pt.comparison_series(plan,costs.prior),field,costs,opt)
    if signal.get("connection")!=q.get("connection"):
        raise ValueError("Changed opening")
    clean,all_rows,partial=arrays(plan,schema,series,field,opt,cuts)
    exp,sweep=charges(plan,frame,schema,costs,opt,q,until)
    legs=q["front_legs"]
    wider,meta=pt.transport_window(clean,field,plan,schema,legs,exp,opt)
    if not wider:
        raise ValueError(meta.get("reject","Unsupported release stratum"))
    worst=min(a for a,b in exp.values()),max(b for a,b in exp.values())
    certain=programs.scalar_tail(schema,opt)
    views={}
    counts={}
    for tag,src in (("intact",clean),("interrupted",all_rows)):
        matched,account=pt.historical_pairs(src,field,opt["min_rows"],uniform=True)
        if not matched or account["blocks"]!=q["blocks"]:
            raise ValueError("Cannot improve sample size with a partial observation")
        cross=join_marginals(src,opt["min_rows"])
        counts[tag]=len(matched)
        for overlap in (False,True):
            suffix=tag+("-covered" if overlap else "-interrupted")
            def entry(b,x,y,w,i,broad):
                if not pt.valid_shape(y,1,opt["service_bound"]):
                    raise ValueError("Incomplete candidate")
                if "paid_floor" in x:
                    # At a matched boundary the only verified counterpart
                    # needed no follow-up. In the marginal clock stress,
                    # transfer just the duration to this same empty-tail
                    # scenario. No answers are joined across layouts.
                    if not broad and pt.releases(plan,schema,y["values"]):
                        raise ValueError("Interrupted turn with added duties")
                    values=partial_prices(x["paid_floor"],sum(y["duration"]),frame.seconds)
                else:
                    if not broad and x["values"]!=y["values"]:
                        raise ValueError("Inconsistent evidence")
                    n=pt.releases(plan,schema,y["values"])
                    extra,loss=worst if broad else exp[n]
                    values=programs.stamp(x,y,legs=legs,budget=frame.seconds,extra=extra,
                             loss=loss,equivalent=not strict or certain or not broad and not n,
                             committed=overlap)
                return Sample(suffix+str(i),b,max(fsum(x["duration"]),fsum(y["duration"])),
                              values,weight=w)
            samples=[entry(*r,i,False) for i,r in enumerate(matched)]
            for name,v in programs.pressures(samples,opt).items():
                views[name+"-"+suffix]=v
            draw=[entry(*r,i,True) for i,r in enumerate(cross)]
            label="forecast-"+suffix
            views[label]=[Sample(label,label,0.,programs.average(draw))]
            if perf_counter()>=until:
                raise TimeoutError
    return programs.select(views,opt),dict(pairs=counts,partial=partial,blocks=q["blocks"],
             pressures=len(views),shared=not strict),sweep


def decide(plan,frame,schema,costs,options,scope,*,delayed=False,strict=False,cuts=None):
    """Ordinary authorization stays necessary, including for the extension."""
    t=perf_counter()
    until=t+options["compute_ms"]*.001
    q=prior_decision(plan,frame,schema,costs,options,scope,delayed=delayed,strict=strict)
    if (not cuts or plan.named or plan.collective or plan.batch or delayed or not plan.gated
        or not options.get("order_safe") or not options.get("matched_direct_prefix")
        or not pt.checks(plan,schema,options,scope,frame,delayed=delayed)
        or options["min_rows"]<4 or q.get("blocks",0)<options["min_rows"]
        or q.get("preferred")!="each" or not q.get("forward_possible")
        or q.get("estimator")!="fixed-continuations" or q.get("unresolved_group")!=0
        or q.get("mismatched")!=0 or q.get("backup_stress") or
        not all(q.get(k,{}).get("ok") for k in ("proof","stream","reference"))):
        return q
    if q.get("why") not in ("incomplete-transport-support","unobserved-reference-continuation"):
        # A timeout after an interleaved query may never be declared a
        # measured failure of the uninterrupted program.
        if q.get("common") and q.get("alternative") in programs.ACTS:
            field=pt.group_kind(plan,schema)
            for row in pt.comparison_series(plan,costs.prior):
                if row["field"]!=field:
                    continue
                for x in row["each"]:
                    if pt.typed(x) and x["status"]!="complete":
                        cut=cuts.get(key(field,row["block"],x))
                        if not cut or not cut.full:
                            q=programs.reset(q,"changed-history-after-fork")
                            q.update(alternative="unsupported")
        if perf_counter()>=until:
            q=programs.reset(q,"calculation-limit")
        return dict(q,compute_s=perf_counter()-t)
    try:
        vote,info,sweep=price(plan,frame,schema,costs,options,q,strict,until,cuts)
        best=vote["selected"]
        r=programs.reset(q,vote["why"])
        r.update(previous_reason=q["why"],scores=vote["scores"],alternative=best,prefix=info)
        r.pop("reject",None)
        if best!="direct":
            if sweep.follow!=plan.follow:
                r["return_order"]=sweep.follow
            if best=="together":
                r.update(changed=True,selected="together")
            elif best=="moving":
                r.update(proof=q["stream"],set_deferred=True,changed=True)
    except (KeyError,ValueError,TimeoutError) as e:
        r=programs.reset(q,"no-bounded-program")
        r.update(prefix={"error":str(e)[:100]})
    if perf_counter()>=until:
        r=programs.reset(r,"calculation-limit")
    return dict(r,compute_s=perf_counter()-t)
