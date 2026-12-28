"""An independent V8 return proposal even when no first-question change is needed.

Only the authorized grouped plan in front of the robot is a candidate.
No task label, answer, hidden world or future service enters the decision.
"""
from dataclasses import replace
from math import isfinite
from time import perf_counter

from research.flexed_v8 import panel_timing as pt
from research.flexed_v8.paired_choice import first_batch as current
from research.flexed_v8.experience import Sample,Price,choose,windows,layout_stress
from research.flexed_v8.receipt_swap import overlap_interval
from research.flexed_v8.paired_support import supported
from research.flexed_v8.scalar_read import shape


def eligible(plan,frame,sensor,costs,opt,scope,delayed):
    return (scope and scope.camera==sensor and scope.independent_follow and scope.parallel
        and scope.defer and scope.combine and not delayed and not frame.pending and plan.batch
        and plan.finish and plan.gated and plan.delay and plan.advance and plan.follow_open
        and not plan.named and not plan.combine_follow and not plan.priority and not plan.immediate_follow
        and not plan.split_at and frame.at==plan.order[0] and len(plan.order)==4
        and len(set(plan.order))==len(set(plan.follow))==4
        and set(plan.follow)==set(map(pt.opposite,plan.order))
        and costs.shots and opt.get("typed_camera") and opt.get("scalar_camera")
        and opt.get("return_sweep") and opt.get("schedule_released") and opt.get("order_safe")
        and not opt.get("disable_experience") and not opt.get("disable_defer")
        and not opt.get("keep_released_order") and opt["min_rows"]>=4
        and not getattr(sensor,"pair_sources",False))


def front_costs(plan,sensor,costs,opt):
    field=pt.group_kind(plan,sensor)
    choices=pt.comparison_series(plan,costs.prior)
    coverage=[]
    for item in choices:
        if item["field"]!=field:
            continue
        groups=[x for x in item["together"] if pt.typed(x)]
        if not groups:
            continue
        if item["disagreement"] or any(not pt.valid_shape(v,1,opt["service_bound"]) for v in groups):
            raise ValueError("Missing or conflicting primary support")
        for v in groups:
            count=pt.releases(plan,sensor,v["values"])
            coverage.append((item["block"],count,v["duration"][0],1./len(groups)))
    if len(set(r[0] for r in coverage))<opt["min_rows"]:
        raise ValueError("Insufficient grouped exposures")
    return coverage


def advantage(cal,back,world,cache,until):
    """No credit for speculative moves. The incumbent can overlap every hop
    between two consecutive released questions. In a scenario with a common
    scalar service failure, the gain is zero. A loss is never discounted.
    """
    plan=cal.plan
    old=plan.route({},world,False)
    new=back.route({},world,False)
    if (old[0]!=new[0] or sorted(old[1:])!=sorted(new[1:]) or
            any(len(x)!=1 for x in old[1:])):
        raise ValueError("Changed service roster")
    if old==new:
        return len(old)-1,0.,cal.exposure_risk(old[1:])
    delta=pt.movement(cal,old)-pt.movement(cal,new)
    if not isfinite(delta) or delta< -1.e-8:
        raise ValueError("An allowed outcome has a longer serial return")
    loss=cal.exposure_risk(old[1:])
    if loss!=cal.exposure_risk(new[1:]) or loss>=1 or cal.extrapolated:
        raise ValueError("Unidentified detail risk")
    credit=0.
    for a,b in zip(old[1:],old[2:]):
        if perf_counter()>=until:
            raise TimeoutError
        k=a[0],b[0]
        if k not in cache:
            bound=overlap_interval(cal,a,cal.move(*k)+cal.shot)
            if not bound:
                raise ValueError("No supported incumbent overlap")
            cache[k]=bound["high"]
        credit+=cache[k]
    net=delta-credit
    return len(old)-1,min(net,net*(1-loss)),loss


def pressure(data,opt):
    groups=windows(data,n=opt["resamples"],minimum=opt["min_rows"])
    if not groups:
        raise ValueError("Sparse support")
    longest={}
    for v in data:
        longest[v.block]=max(v.duration,longest.get(v.block,0.))
    tail=sorted(longest.values(),reverse=True)[(len(longest)-1)//4]
    groups["slow"]=[s for s in data if longest[s.block]>=tail]
    cells={s.key:s for s in data}
    book={name:[replace(s,outcome=(s.outcome[0].lower-s.outcome[1].upper,)) for s in samples]
          for name,samples in groups.items() if name=="empirical" or name.startswith("blocks-")}
    groups["orbit"]=[cells[s.key] for s in layout_stress(book)]
    return groups


def price(plan,frame,sensor,costs,opt,until):
    bank=costs.prior["scalar_bank"]
    code=shape(sensor,sensor.name(plan.follow[0]))
    if (code not in opt["scalar_shapes"] or code not in supported(bank,opt["min_rows"])
            or any(sensor.name(k)!=sensor.name(plan.follow[0]) for k in plan.follow)):
        raise ValueError("Ordered reader does not have a common scalar role")
    services=front_costs(plan,sensor,costs,opt)
    rev=tuple(pt.opposite(k) for k in reversed(plan.order))
    if rev==plan.follow:
        raise ValueError("Already a return sweep")
    proposed=replace(plan,follow=rev)
    worlds=tuple(plan.active_bits({}))
    window=replace(frame,seconds=frame.seconds-opt["compute_ms"]*.001)
    edges={}
    routes=[{p.route({},w,False) for w in worlds} for p in (plan,proposed)]
    proof=[pt.reserve(tours,window,costs.goals,opt,legs=edges,until=until) for tours in routes]
    if not all(b["ok"] for b in proof):
        raise ValueError("Joint budget or return proof failed")
    cal=pt.Calendar(plan,sensor,frame,costs,opt,0.)
    charge={}
    limits={}
    risk={}
    for world in worlds:
        n,value,prob=advantage(cal,proposed,world,charge,until)
        if prob>=1 or cal.extrapolated:
            raise ValueError("Missing risk evidence")
        risk[n]=max(risk.get(n,0.),prob)
        limits[n]=min(limits.get(n,value),value)
    # The common service term is removed under the same scalar-robot
    # hypothesis. Use nonnegative translated costs with *identical* risk
    # bounds. The 40ms decision cost is charged to the candidate below.
    data=[]
    for i,(block,n,t,weight) in enumerate(services):
        difference=limits[n]
        a,b=max(difference,0.),max(-difference,0.)
        p=risk[n]
        data.append(Sample(str(i),block,t,(Price(a,a,p,p),Price(b,b,p,p)),weight=weight))
    if perf_counter()>=until:
        raise TimeoutError
    groups=pressure(data,opt)
    pick=choose("supplied",("return",),groups,
                lambda k,s:s.outcome[int(k=="return")],
                overhead=opt["compute_ms"]*.001,margin=opt["margin"])
    return pick,dict(terms=limits,loss=risk,order=rev,branches=len(worlds),reference=proof[0],proof=proof[1],
                     groups=len(set(d.block for d in data)),pressures=len(groups))


def select(plan,frame,sensor,costs,options,scope,*,delayed=False):
    start=perf_counter()
    until=start+options["compute_ms"]*.001
    quote=current(plan,frame,sensor,costs,options,scope,delayed=delayed)
    if (not eligible(plan,frame,sensor,costs,options,scope,delayed) or quote.get("changed")
            or quote.get("selected")!="together"):
        return quote
    try:
        p,q=price(plan,frame,sensor,costs,options,until)
        note=dict(value=p["scores"]["return"],branches=q["branches"],limits=q["terms"],loss=q["loss"],
                  sources=q["groups"],pressures=q["pressures"])
        if p["selected"]=="return" and perf_counter()<until:
            quote=dict(quote,changed=True,return_order=q["order"],proof=q["proof"],
                       reference=q["reference"],why="bounded-return-order")
    except (ValueError,KeyError,TimeoutError) as exc:
        note={"held":str(exc)[:125]}
    if perf_counter()>=until:
        quote=dict(quote,changed=False,why="calculation-limit")
        quote.pop("return_order",None)
    return dict(quote,return_pricing=note,compute_s=perf_counter()-start)
