"""V8 §V: compare two written continuations with one common unchanged plan.

The scheduling function below takes the ordinary in-memory first_batch
arguments. Neither the scoring environment nor its selected future phase
is accessible here. The previous deployment and its manifests stay intact.
"""
from dataclasses import replace
from math import isfinite
from time import perf_counter

from research.flexed_v8 import panel_timing as phases
from research.flexed_v8.connection import condition
from research.flexed_v8.experience import Sample,Price,choose,windows,layout_stress
from research.flexed_v8.paired_choice import first_batch as previous

PROGRAMS=("moving","together")


def groups(samples,wide,opt):
    """The union of adverse layout draws is applied to *both* programs."""
    g=windows(samples,n=opt["resamples"],minimum=opt["min_rows"])
    if not g:
        return {}
    base={x.key:x for x in samples}
    if len(base)!=len(samples):
        raise ValueError("Repeated historical timing")
    for i,a in enumerate(PROGRAMS):
        rows={k:[replace(x,outcome=(x.outcome[i],)) for x in group]
              for k,group in g.items() if not k.startswith("orbit-")}
        g["orbit-"+a]=[base[x.key] for x in layout_stress(rows)]
    for i,r in enumerate(wide):
        g["transfer-%d"%i]=[Sample("cross-%d"%i,"cross",0.,r)]
    return g


def score(bag,opt):
    """Signed improvements already include the cost of the remaining tasks.

    One scalar offset per paired situation cancels in §V Eq. 5. These
    differences must not be reported as absolute task time predictions.
    """
    def price(mode,item):
        g=item.outcome
        if len(g)!=2 or not all(isfinite(x) for x in g):
            raise ValueError("Unbounded program")
        base=max(0.,*g)
        time=base if mode=="direct" else base-g[PROGRAMS.index(mode)]
        return Price(time,time)
    return choose("direct",PROGRAMS,bag,price,margin=opt["margin"],
                  overhead=opt["compute_ms"]*.001)


def differences(x,y,legs,extra,loss):
    if x["status"]=="timeout":
        return 0.,0.
    if not 0<=loss<=1:
        raise ValueError("Unsupported follow-up")
    rho=phases.direct_floor(x)+extra
    future=phases.service_span(x,legs)
    grouped=sum(y["duration"])
    # Untimed interleaved primary readings cost zero in the direct lower
    # bound, even when a separate continuous sequence is available.
    return tuple(phases.conditional_credit(rho-s,loss) for s in (future,grouped))


def wide_control(series,field,plan,schema,legs,adj,opt):
    """Retain an independent, broad marginal exposure stress.

    The same worst route and follow-up risk are used for every layout.
    The original transfer screen also checks partially observed exposures.
    A reference without an uninterrupted timing stream earns no movement
    credit. Never invent the missing measurements of that trajectory.
    """
    direct=[0.]*len(legs)
    prices,metadata=phases.transport_window(series,field,plan,schema,direct,adj,opt)
    if not prices:
        raise ValueError("Missing direct-transfer support")
    broad=sum(x.weight*x.outcome[0] for x in prices)/sum(x.weight for x in prices)
    extra=min(x for x,_ in adj.values())
    loss=max(r for _,r in adj.values())
    exposures=[]
    for r in series:
        if r["field"]!=field:
            continue
        dx=[]
        for x in r["each"]:
            if not phases.typed(x):
                continue
            if x["status"]=="timeout":
                dx.append(0.)
            elif phases.valid_shape(x,4,opt["service_bound"]):
                delta=phases.direct_floor(x)+extra-phases.service_span(x,legs)
                dx.append(phases.conditional_credit(delta,loss))
            else:
                # A recovered reference may have a lower bound but no
                # admissible price for a four-job moving stream.
                dx.append(0.)
        if dx:
            exposures.append(sum(dx)/len(dx))
    if len(exposures)<opt["min_rows"]:
        raise ValueError("Insufficient broad coverage")
    return (sum(exposures)/len(exposures),broad)


def comparison(p,camera,costs,opt,baseline,until):
    field=phases.group_kind(p,camera)
    history=phases.comparison_series(p,costs.prior)
    series,event=condition(history,field,costs,opt)
    if event.get("connection")!=baseline.get("connection"):
        raise ValueError("Changed opening")
    def adjust(x):
        return phases.direct_sample(x,p,camera,opt) if (
            not p.collective and opt.get("matched_direct_prefix")) else x
    series=[dict(r,each=list(map(adjust,r["each"]))) if r["field"]==field else r for r in series]
    rows,info=phases.historical_pairs(series,field,opt["min_rows"],uniform=True)
    if not rows or any(v!=baseline.get(k) for k,v in info.items()):
        raise ValueError("Changed matched layouts")
    legs=baseline["front_legs"]
    adj=baseline["by_released"]
    items=[]
    for i,(b,x,y,w) in enumerate(rows):
        if perf_counter()>=until:
            raise TimeoutError
        if x["status"] not in ("timeout","complete") or not phases.valid_shape(y,1,opt["service_bound"]):
            raise ValueError("Incomplete alternative")
        if x["status"]=="complete" and not phases.valid_shape(x,4,opt["service_bound"]):
            raise ValueError("Incomplete stream")
        count=phases.releases(p,camera,y["values"])
        if x["status"]=="complete" and phases.releases(p,camera,x["values"])!=count:
            raise ValueError("Different contingent duties")
        sample=differences(x,y,legs,*adj[count])
        items.append(Sample("pair-%d"%i,b,max(sum(x["duration"]),sum(y["duration"])),sample,weight=w))
    broad=wide_control(series,field,p,camera,legs,adj,opt)
    bag=groups(items,(broad,),opt)
    vote=score(bag,opt)
    return vote,dict(windows=len(bag),transfer=broad,
                      moving_mean=sum(x.weight*x.outcome[0] for x in items)/sum(x.weight for x in items),
                      joint_mean=sum(x.weight*x.outcome[1] for x in items)/sum(x.weight for x in items))


def reset(standard,why):
    r=dict(standard,selected=standard["preferred"],changed=False,why=why)
    for k in ("set_deferred","return_order"):
        r.pop(k,None)
    return r
def decide(plan,frame,schema,costs,options,scope,*,delayed=False):
    """Only replace a completed, feasible two-way economic comparison.

    Any unfamiliar authority, low support, failed combined measurement,
    unbounded program or missing joint guard leaves the frozen behavior.
    No nominal horizon, risk margin, movement limit or skill is expanded.
    """
    start=perf_counter()
    until=start+options["compute_ms"]*.001
    prior=previous(plan,frame,schema,costs,options,scope,delayed=delayed)
    if (plan.batch or delayed or not options.get("order_safe")
            or prior.get("estimator")!="fixed-continuations" or
            prior.get("preferred")!="each" or not prior.get("forward_possible") or
            not all(prior.get(k,{}).get("ok") for k in ("proof","stream","reference")) or
            not prior.get("scores",{}).get("together") or
            prior["scores"]["together"].get("risk_delta",1)>0 or
            prior.get("why") not in ("preserve","paired-bound")):
        return prior
    try:
        vote,diagnostic=comparison(plan,schema,costs,options,prior,until)
        best=vote["selected"]
        q=reset(prior,vote["why"])
        q.update(versus=prior["selected"],old_scores=prior["scores"],scores=vote["scores"],
                 alternative=best,common=diagnostic)
        if best!="direct":
            sweep=prior.get("sweep_check",{})
            if sweep.get("dominates") and sweep.get("proof",{}).get("ok"):
                q["return_order"]=tuple(phases.opposite(k) for k in reversed(plan.order))
            if best=="together":
                q.update(changed=True,selected="together")
            else:
                # Actual dispatch and every in-flight departure still go
                # through the regular receipt, resource and movement gates.
                q.update(proof=prior["stream"],set_deferred=not plan.collective,
                         changed=bool(not plan.collective or q.get("return_order")))
    except (KeyError,ValueError,TimeoutError):
        q=dict(prior,alternative="unsupported")
    if perf_counter()>=until:
        q=reset(q,"calculation-limit")
    q.update(compute_s=perf_counter()-start)
    return q
