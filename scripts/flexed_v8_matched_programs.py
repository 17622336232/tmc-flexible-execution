"""Common history and outcome-sensitive cost bounds for three V8 programs.

The global history is a timing stress only. A reading is never constructed
or transferred, and the program is chosen before a camera is activated.
"""
from collections import Counter,defaultdict
from dataclasses import replace
from math import fsum,isfinite
from time import perf_counter

from research.flexed_v8.experience import Sample,Price,choose,windows,layout_stress
from research.flexed_v8 import panel_timing as pt
from research.flexed_v8.scalar_read import shape
from scripts.flexed_v8_mission_price import PROGRAMS,condition,previous,reset

ACTS=("direct",)+PROGRAMS


def loss_bound(cost,loss,budget):
    if not(0<=loss<=1 and 0<=cost<=budget):
        raise ValueError("Unexpected terminal interval")
    x=cost*(1-loss)+budget*loss
    return Price(x,x,loss,loss)


def paid_prefix(x,p,camera,opt):
    """Stop before a counterfactual detail would have altered the context."""
    seen=[]
    for obs,t in zip(x["observations"],x["duration"]):
        if obs["status"]!="complete" or len(obs["outcome"])!=1:
            break
        seen.append((obs["outcome"][0],t))
    # Only an interruption in the same, unmodified request sequence can
    # count as a known failure of the reference program.
    if not p.collective:
        match=camera.matches if p.gated else lambda v:v is dict(p.filters)["blocked"]
        for n,(value,_) in enumerate(seen,1):
            if match(value):
                return sum(t for _,t in seen[:n]),False
    return sum(t for _,t in seen),x["status"]=="timeout"


def stamp(x,y,*,legs,budget,extra,loss,equivalent,committed):
    """Cost differentials use one remaining budget; no favourable credit for outages.

    An unchanged suffix and common motion cancel only under the stated
    empirical condition. If the contract has not justified sharing,
    evaluate against the full interval. Never count the missing calls.
    """
    if (not 0<=loss<=1 or budget<=0 or not isfinite(budget) or
            x["status"] not in ("complete","timeout") or y["status"]!="complete"):
        raise ValueError("Unbounded contract")
    left=max(0.,-extra)
    group=sum(y["duration"])+left
    full=Price(budget,budget,1.,1.)
    if x["status"]=="timeout":
        paid,terminal=x["paid"]
        # The continuous stream actually failed. A different direct
        # history may have diverged at its first triggered follow-up.
        rho=full if terminal else Price(min(paid+max(extra,0.),budget),budget,0.,1.)
        candidate=loss_bound(group,loss,budget) if equivalent else Price.unknown(budget)
        # Pairing with an interruption may veto but cannot earn positive gain.
        guarded=Price(candidate.lower,max(rho.lower,candidate.upper),
                      candidate.failure_low,candidate.failure_high)
        return rho,full,guarded
    lower=pt.direct_floor(x)+max(0.,extra)
    flow=pt.service_span(x,legs) if committed else sum(x["duration"])
    if not equivalent or loss==1.:
        return Price(min(lower,budget),budget,0.,1.),Price.unknown(budget),Price.unknown(budget)
    # The same conditional tail is an empirical hypothesis, not proof
    # that all future answers agree. Risk is represented at every node.
    return tuple(loss_bound(v,loss,budget) for v in (lower,flow+left,group))


def pressures(rows,opt):
    """Whole-layout slow tail. Keep tied blocks and both adverse permutations."""
    g=windows(rows,n=opt["resamples"],minimum=opt["min_rows"])
    if not g:
        raise ValueError("Not enough paired services")
    longest=defaultdict(float)
    for v in rows:
        longest[v.block]=max(longest[v.block],v.duration)
    cut=sorted(longest.values(),reverse=True)[(len(longest)-1)//4]
    g["slow"]=[v for v in rows if longest[v.block]>=cut]
    index={r.key:r for r in rows}
    if len(index)!=len(rows):
        raise ValueError("Reused assessment")
    for i,mode in enumerate(PROGRAMS,1):
        # Both adverse draws are evaluated on all programs; also cover
        # the adverse failure difference independently of time.
        for adverse in (False,True):
            transformed={}
            for row in rows:
                a,b=row.outcome[0],row.outcome[i]
                t=(a.failure_low-b.failure_high) if adverse else (a.lower-b.upper)
                transformed[row.key]=replace(row,outcome=(t,))
            book={name:[transformed[v.key] for v in xs] for name,xs in g.items()
                  if name=="empirical" or name.startswith("blocks-")}
            g["orbit-%s-%d"%(mode,adverse)]=[index[s.key] for s in layout_stress(book)]
    return g


def select(g,opt):
    return choose("direct",PROGRAMS,g,lambda mode,s:s.outcome[ACTS.index(mode)],
                  overhead=opt["compute_ms"]*.001,margin=opt["margin"])


def scalar_tail(schema,opt):
    return (not getattr(schema,"pair_sources",False) and opt.get("scalar_camera") and
            shape(schema,schema.name("D1")) in opt.get("scalar_shapes",()))


def paired(plan,schema,costs,opt,q):
    field=pt.group_kind(plan,schema)
    raw=pt.comparison_series(plan,costs.prior)
    series,event=condition(raw,field,costs,opt)
    if event.get("connection")!=q.get("connection"):
        raise ValueError("Opening mismatch")
    def charge(x):
        if x["status"]=="timeout":
            return dict(x,paid=paid_prefix(x,plan,schema,opt))
        return pt.direct_sample(x,plan,schema,opt) if not plan.collective else x
    series=[dict(r,each=list(map(charge,r["each"]))) for r in series if r["field"]==field]
    rows,account=pt.historical_pairs(series,field,opt["min_rows"],uniform=True)
    if (not rows or any(q.get(k)!=v for k,v in account.items()) or
            any(x["status"] not in ("complete","timeout") for _,x,y,w in rows)):
        raise ValueError("Invalid matched history")
    for b,x,y,_ in rows:
        if not pt.valid_shape(y,1,opt["service_bound"]):
            raise ValueError("Alternative has missing service")
        if x["status"]=="complete" and (not pt.valid_shape(x,4,opt["service_bound"])
                   or x["values"]!=y["values"]):
            raise ValueError("Different measurements")
    return rows,series
def expand(series,opt):
    """Product of timing marginals, one unit of mass per observed layout.

    Project both columns from exactly the same cells. No primary value
    borrowed from the other layout enters the robot. Refuse unresolved
    streams rather than adding a fabricated zero to the moving column.
    """
    panels=[]
    for field,width in (("each",4),("together",1)):
        side=[]
        for r in series:
            samples=[x for x in r[field] if pt.typed(x)]
            if not samples:
                continue
            for sample in samples:
                if not (field=="each" and sample["status"]=="timeout"
                        or pt.valid_shape(sample,width,opt["service_bound"])):
                    raise ValueError("No common timing marginal")
                side.append((r["block"],sample,1./len(samples)))
        if len({b for b,x,w in side})<opt["min_rows"]:
            raise ValueError("Missing timing sources")
        panels.append(side)
    return [(ax+"/"+ay,x,y,wx*wy) for ax,x,wx in panels[0] for ay,y,wy in panels[1]]


def average(draws):
    mass=fsum(x.weight for x in draws)
    if not mass:
        raise ValueError("Empty timing pressure")
    out=[]
    for i in range(3):
        p=[]
        for k in ("lower","upper","failure_low","failure_high"):
            p.append(fsum(getattr(x.outcome[i],k)*x.weight for x in draws)/mass)
        out.append(Price(p[0],p[1],min(p[2],1.),min(p[3],1.)))
    return tuple(out)


def evaluate(plan,frame,schema,costs,opt,q,strict,until):
    rows,series=paired(plan,schema,costs,opt,q)
    exposures=q["by_released"]
    worst=(min(a for a,_ in exposures.values()),max(b for _,b in exposures.values()))
    panels=expand(series,opt)
    legs=q["front_legs"]
    certain=scalar_tail(schema,opt)
    group={}
    count=Counter()
    for overlap in (False,True):
        suffix="-covered" if overlap else "-interrupted"
        def one(b,x,y,w,tag,i):
            n=pt.releases(plan,schema,y["values"])
            broad=tag=="exposure"
            delta,loss=worst if broad else exposures[n]
            eq=not strict or certain or not broad and not n
            names=tag+suffix+str(i)
            if not overlap and not broad:
                count["uncertain"]+=int(not eq)
                count["timeout"]+=int(x["status"]=="timeout")
                count["tail"]+=int(loss>0)
            value=stamp(x,y,legs=legs,budget=frame.seconds,extra=delta,loss=loss,
                        equivalent=eq,committed=overlap)
            return Sample(names,b,max(sum(x["duration"]),sum(y["duration"])),value,weight=w)
        matched=[one(b,x,y,w,"matched",i) for i,(b,x,y,w) in enumerate(rows)]
        for name,records in pressures(matched,opt).items():
            group[name+suffix]=records
        extended=[one(b,x,y,w,"exposure",i) for i,(b,x,y,w) in enumerate(panels)]
        for name,view in (("broad",extended),("complete",[s for s,r in zip(extended,panels)
                                                        if r[1]["status"]=="complete"])):
            name+=suffix
            group[name]=[Sample(name,name,0.,average(view))]
        if perf_counter()>until:
            raise TimeoutError
    vote=select(group,opt)
    return vote,dict(paired=len(rows),broad=len(panels),scenarios=len(group),risk=dict(count),
                     empirical_failures=[p.failure_high for p in average(group["empirical-covered"])],
                     peak_failures=[s["risk_delta"] for s in vote["scores"].values()],
                     declared_stationarity=not strict,scalar=bool(certain))


def decide(plan,frame,schema,costs,options,scope,*,delayed=False,strict=False):
    start=perf_counter()
    until=start+options["compute_ms"]*.001
    prior=previous(plan,frame,schema,costs,options,scope,delayed=delayed)
    if (plan.batch or delayed or not options.get("order_safe") or
            prior.get("estimator")!="fixed-continuations" or
            prior.get("preferred")!="each" or not prior.get("forward_possible") or
            not all(prior.get(k,{}).get("ok") for k in ("proof","stream","reference")) or
            not prior.get("scores",{}).get("together") or
            prior["scores"]["together"].get("risk_delta",1)>0 or
            prior.get("why") not in ("preserve","paired-bound")):
        return prior
    try:
        vote,note=evaluate(plan,frame,schema,costs,options,prior,strict,until)
        q=reset(prior,vote["why"])
        best=vote["selected"]
        q.update(versus=prior["selected"],old_scores=prior["scores"],scores=vote["scores"],
                 alternative=best,common=note)
        if best!="direct":
            sweep=prior.get("sweep_check",{})
            if sweep.get("dominates") and sweep.get("proof",{}).get("ok"):
                q["return_order"]=tuple(pt.opposite(k) for k in reversed(plan.order))
            if best=="together":
                q.update(changed=True,selected="together")
            else:
                q.update(proof=prior["stream"],set_deferred=not plan.collective,
                         changed=bool(not plan.collective or q.get("return_order")))
    except (KeyError,ValueError,TimeoutError) as e:
        q=reset(prior,"no-common-support")
        q.update(alternative="unsupported",common={"error":str(e)[:80]})
    if perf_counter()>=until:
        q=reset(q,"calculation-limit")
    q.update(compute_s=perf_counter()-start)
    return q
