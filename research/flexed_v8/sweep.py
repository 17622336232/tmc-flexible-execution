"""Time a sequence of authorized requests against one flight and one shutter.

Only the original controller can introduce a sweep. This module sees offered
order, observations, clocks and budgets, never the world or required report.
A two-photo request does not certify either field.
"""
from itertools import product
from math import isfinite
from time import perf_counter

from .mobile import detail
from .survey_reserve import packets,reverse_time


def applicable(state,opt):
    path=state.order
    return (bool(opt.get("sweep_pipeline")) and bool(opt.get("retained_sources"))
            and state.shutter and len(path) in (4,6) and len(set(path))==len(path)
            and state.at==path[0] and not state.facts and state.age==0.
            and all(isinstance(k,str) and k.startswith("S") and k[1:].isdigit() for k in path)
            and all(abs(int(a[1:])-int(b[1:]))==1 for a,b in zip(path,path[1:]))
            and all(isfinite(x) and x>0 for x in (state.sends,state.remaining,state.motion_left)))


def figures(opt):
    return tuple(opt[q+"_bound"] for q in ("move","photo","service","home","check"))


def survey_time(groups,opt):
    """The first image already exists. Do not count movement twice.

    Take a separate fresh exposure at the first pose before leaving it.
    On each request retain one for the second pose, then capture the next
    two mandatory views and the first one's reserve. Abort or renegotiate
    on a plan change. Consecutive packets never use the server together.
    """
    m,p,a,h,c=figures(opt)
    leg=m+p+c
    spare=p+c
    stage=max(a,2*leg+2*spare)+c
    return spare+leg+(len(groups)-1)*stage+max(a,spare)+c


def inbound(order,positives,repeat,opt):
    """Price the fixed reverse walk. A repeat is still unknown on arrival.

    On the reverse sweep a closeup is only taken AFTER a positive.
    'repeat' means a survey failed both its initial and its distinct
    backup reading. With three missing fields this can occur at one
    site at most. Include a fresh visit there, even on negative branches.
    """
    visits=[]
    for site in reversed(order):
        if site==repeat:
            visits.append(site)
        if site in positives:
            visits.append(detail(site))
    seconds,movement,n=reverse_time(order[-1],visits,opt,spares=3)
    # reverse_time charged the third attempt for a repeated S. It is one
    # of the three repairs, not a fourth. Its repositioning is never free.
    _,_,a,_,c=figures(opt)
    return seconds+(3-int(repeat is not None))*(a+c),movement,n+3-int(repeat is not None)


def reserve(state,opt):
    """Cover one to three omissions and an independent final acknowledgement.

    Original fresh exposures are never submitted twice as new evidence.
    At a stationary retry, the next spare can be acquired during the
    preceding response. While leaving a D, paid time includes all three
    separate spares before the first leg away, even if none is used.
    """
    t0=perf_counter()
    if not applicable(state,opt):
        return dict(ok=False,why="no-offer")
    m,p,a,h,c=figures(opt)
    if (any(not isfinite(v) or v<=0 for v in (m,p,a,h,c)) or a<3*(p+c)):
        return dict(ok=False,why="camera-window")
    path=state.order
    groups=packets(path)
    head=survey_time(groups,opt)
    end=h+p+a+2*c
    travel=(len(path)-1)*m+h
    cap=[0.,0.,0]
    count=0
    for bits in product((True,False),repeat=len(path)):
        positives={site for site,bit in zip(path,bits) if bit}
        for site in (None,)+path:
            seconds,body,n=inbound(path,positives,site,opt)
            cap[0]=max(cap[0],head+seconds+end)
            cap[1]=max(cap[1],travel+body)
            cap[2]=max(cap[2],n+len(groups)+1)
            count+=1
    t,f,n=cap
    why=("requests" if n>state.sends else "time" if t>=state.remaining else
         "motion" if f>=state.motion_left else "covered")
    if perf_counter()-t0>opt["compute_ms"]/1000:
        why="calculation-limit"
    return dict(ok=why=="covered",why=why,seconds=t,motion=f,sends=n,
                mode="sweep",cases=count,packets=[list(row) for row in groups],
                first_bound=head,preserve=True,recover_fields=3,extra_confirmation=True)
def paid(state,opt,proof,*,packet,now,left,slots,pending=False,ready=0):
    """Check real budget on dispatch, after preparation, and again during work.

    'ready' counts the next pair's mandatory positions already reached.
    No service credit here, even if the response has partially elapsed.
    No prediction of how much preparation a future turn will take.
    """
    m,p,a,_,c=figures(opt)
    groups=proof["packets"]
    if (not proof.get("ok") or proof.get("mode")!="sweep" or not 0<=packet<len(groups)
            or tuple(v for g in groups for v in g)!=state.order or ready not in (0,1,2)
            or (ready and (not pending or packet+1>=len(groups)))
            or any(not isfinite(v) or v<0 for v in (now,left,slots))):
        return dict(ok=False,why="booking")
    stage=max(a,2*(m+p+c)+2*(p+c))+c
    t=proof["seconds"]-(m+2*p+2*c)-packet*stage
    f=proof["motion"]-(1+2*packet+ready)*m
    n=proof["sends"]-packet-int(pending)
    why="time" if t>=now else "requests" if n>slots else "motion" if f>=left else "covered"
    return dict(ok=why=="covered",why=why,seconds=t,motion=f,sends=n)


def equal_return(order,legs,spare,single,pair,open_first):
    """Compare at last required face. Same reverse itinerary on both sides."""
    if len(order)!=len(legs)+1 or len(order)%2 or len(legs)<3:
        raise ValueError("Unmatched stages")
    # Give every later ordinary question the full overlap of the next
    # flight, including when it may actually have to wait for admission.
    ideal=sum(max(t,(single[0] if i==0 else single[1])) for i,t in enumerate(legs))+single[1]
    ordinary=ideal if open_first else ideal+min(single[0],legs[0])
    sweep=spare+legs[0]+max(pair,spare)
    for i in range(1,len(legs),2):
        sweep+=max(pair,legs[i]+legs[i+1]+2*spare)
    return ordinary,sweep,ideal


def estimate(state,costs,opt):
    """Same-call-size historical support, one vote per development group.

    The first single exposure has only the home reference. Later ones have
    one more historical photo. Do not mix the original controller prompt
    with the enhanced one. Timeouts stay in the failure analysis.
    """
    from collections import defaultdict
    from dataclasses import replace
    from statistics import mean,median
    from .mobile import certificate,distance
    if not applicable(state,opt) or not costs.shots:
        return dict(reason="unsupported-sweep")
    static=costs.prior.get("adjacent_surveys",[])
    minimum=max(3,opt["min_rows"])
    if (len(static)<minimum or len(set(v["case"] for v in static))!=len(static)
            or any(not v["ok"] or not isfinite(v["duration"]) or v["duration"]<=0
                   or len(set(v["sources"]))!=2 for v in static)):
        return dict(reason="unsupported-pair")
    mobile=defaultdict(lambda:defaultdict(list))
    seen=lost=0
    for r in costs.prior.get("mobile",[]):
        if r["role"]!="S" or r["n"] not in (2,3) or r["block"].endswith("/original"):
            continue
        seen+=1
        if not isfinite(r["duration"]) or r["duration"]<=0:
            return dict(reason="invalid-clock")
        if (r["status"]=="network_error" or
            r["status"]=="timeout" and 44.5<=r["duration"]<=45.5) and r["outcome"] is None:
            lost+=1
            continue
        if r["status"]!="complete" or type(r["outcome"]) is not bool:
            return dict(reason="uncertain-single")
        mobile[r["block"].split("/")[0]][r["n"]].append(r["duration"])
    blocks=[(median(v[2]),median(v[3])) for v in mobile.values() if v[2] and v[3]]
    if len(blocks)<minimum:
        return dict(reason="insufficient-history")
    if any(distance(costs.goals[x],costs.goals[y])>opt["leg_span"]
           for x,y in zip(state.order,state.order[1:])):
        return dict(reason="distant-stop")
    compute=opt["compute_ms"]/1000.
    extra=median(costs.shots)
    legs=[costs.travel(a,b)+extra for a,b in zip(state.order,state.order[1:])]
    if any(not isfinite(x) or x<=0 for x in legs+[extra]):
        return dict(reason="invalid-leg")
    prior=certificate(replace(state,sends=state.sends-1),state.order[1],costs,opt)
    # Leave out all pairs sharing one image, not just one result row.
    clocks=[mean(v["duration"] for v in static)]
    for source in {k for v in static for k in v["sources"]}:
        rest=[v["duration"] for v in static if source not in v["sources"]]
        if len(rest)<2:
            return dict(reason="insufficient-independent-views")
        clocks.append(mean(rest))
    values=[equal_return(state.order,legs,extra,t,max(clocks),prior["ok"]) for t in blocks]
    # One high-latency group cannot by itself force a recommendation.
    def low(x):
        return min(median(x),(sum(x)-max(x))/(len(x)-1))
    task=low([x[0] for x in values])
    optimistic=low([x[2] for x in values])
    combined=values[0][1]
    outage=max(costs.prior.get("entry_outage",0.),lost/seen)
    # Assume common service shocks, no benefit from fewer calls failing.
    # Any additional whole-sweep semantic risk pays the rest of the mission.
    risk=opt.get("sweep_extra_risk",0.)
    if not all(isfinite(x) and 0<=x<=1 for x in (risk,outage)):
        return dict(reason="unsupported-risk")
    fee=compute*(1+len(state.order))
    net=(task-combined)*(1-outage)-fee
    return dict(reason="matched",gain_s=net-risk*state.remaining,blocks=len(blocks),outages=lost,
            loss_fraction=outage,extra_risk=risk,break_even_risk=net/state.remaining,
            first_overlap=prior["ok"],first_guard=prior["why"],single_s=task,pair_s=combined,
            working_legs=legs,spare_s=extra,fee_s=fee,clock_s=max(clocks),sources=len(static),
            ideal_async_s=optimistic,ideal_gain_s=(optimistic-combined)*(1-outage)-fee-risk*state.remaining)


def propose(state,costs,opt,method,can_redirect):
    start=perf_counter()
    if not can_redirect:
        return dict(selected="single",why="no-delegation",proof=dict(ok=False),compute_s=perf_counter()-start)
    proof=reserve(state,opt)
    value={}
    answer=dict(at=state.at,selected="single",proof=proof,why=proof["why"])
    if proof["ok"]:
        if method=="without-history":
            yes=True
            answer["why"]="fixed-pipeline"
        elif method=="flexed":
            value=estimate(state,costs,opt)
            yes=value["reason"]=="matched" and value["gain_s"]>opt["margin"]
            answer.update(value=value,why="empirical-pipeline" if yes else
                          value["reason"] if value["reason"]!="matched" else "preserve")
        else:
            yes=False
        if yes:
            answer.update(selected="combine",target=state.order[1],next_site=state.order[2])
    answer["compute_s"]=perf_counter()-start
    if answer["compute_s"]>opt["compute_ms"]/1000.:
        answer.update(selected="single",why="calculation-limit")
    return answer
def return_option(state,opt,remaining):
    """Select a paid return overlap only if the ordinary serial walk is tight.

    The current exposure and reservation have been paid. Extra inquiries
    during the sweep reduce the remaining loss allowance. Never anticipate
    whether a still open survey releases a close-up.
    """
    from .inbound import hops
    if (type(remaining) is not int or not 0<=remaining<=3 or state.at=="H"
            or not state.order or not state.shutter or state.at in state.facts):
        return None
    pending=[k for k in state.order if k not in state.facts]
    if len(pending)>3 or any(type(state.facts[k]) is not bool for k in state.order if k in state.facts):
        return None
    t0=perf_counter()
    m,p,a,h,c=figures(opt)
    serial=t=f=n=0.
    next_steps=set()
    for bits in product((False,True),repeat=len(pending)):
        outcome={**state.facts,**dict(zip(pending,bits))}
        route=[]
        for k in reversed(state.order):
            if k in pending:
                route.append(k)
            if outcome[k] and detail(k) not in state.facts:
                route.append(detail(k))
        if not route or route[0]!=state.at:
            return None
        seconds,motion,calls=reverse_time(state.at,route,opt,spares=remaining)
        moves=sum(hops(a1,b1) for a1,b1 in zip(route,route[1:]))
        home=h+p+a+2*c
        serial=max(serial,(moves*(m+c)+(len(route)-1)*(p+a+c)+a+c
                           +remaining*(p+a+2*c)+home))
        t=max(t,seconds-p+remaining*(a+c)+home)
        f=max(f,motion+h)
        n=max(n,calls+remaining)
        next_steps.add(route[1] if len(route)>1 else "H")
    if serial<state.remaining or t>=state.remaining or f>=state.motion_left or n>state.sends:
        return None
    # An adjacent D can be a real two-leg flight via an observed position.
    # A survey awaits its own positive; a longer trip is charged serially.
    goal=next(iter(next_steps)) if len(next_steps)==1 else None
    if not (goal and goal!="H" and state.at.startswith("D")
            and abs(int(goal[1:])-int(state.at[1:]))<=1):
        goal=None
    proof=dict(ok=True,why="paid-return",sends=n,motion=f,seconds=t,
               serial_s=serial,repair=remaining,retry_legs=4)
    return dict(at=state.at,age=state.age,pending=state.work(),selected="backtrack" if goal else "wait",
                target=goal,why="sweep-recovery",proof=proof,compute_s=perf_counter()-t0)
