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


def forward(state):
    return tuple(k for k in state.order if k not in state.facts)


def applicable(state,opt):
    path=state.order
    if (not opt.get("sweep_pipeline") or not opt.get("retained_sources") or not state.shutter
            or len(path)>6 or len(path)<4 or state.age!=0.
            or any(not isinstance(k,str) or not k.startswith("S") or not k[1:].isdigit() for k in path)
            or len(set(path))!=len(path)
            or any(abs(int(a[1:])-int(b[1:]))!=1 for a,b in zip(path,path[1:]))
            or any(not isfinite(x) or x<=0 for x in (state.sends,state.remaining,state.motion_left))):
        return False
    todo=forward(state)
    if (len(todo) not in (4,6) or state.at!=todo[0] or path[-len(todo):]!=todo
            or (state.facts and not opt.get("sweep_restart"))):
        return False
    checked=set(path)-set(todo)
    if any(type(state.facts[k]) is not bool for k in checked):
        return False
    permitted={detail(k) for k in checked if state.facts[k]}
    if set(state.facts)-checked-permitted:
        return False
    return all(isinstance(state.facts[k],str) and state.facts[k].strip()
               for k in permitted.intersection(state.facts))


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


def inbound(order,positives,repeat,opt,already=(),*,local_detail=False):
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
        if site in positives and detail(site) not in already:
            visits.append(detail(site))
    seconds,movement,n=reverse_time(order[-1],visits,opt,spares=3)
    # reverse_time charged the third attempt for a repeated S. It is one
    # of the three repairs, not a fourth. Its repositioning is never free.
    _,p,a,_,c=figures(opt)
    # A record-only final packet may need one fresh picture and one
    # additional instruction before the return. This event requires every
    # front to have been accepted on its ordinary turn. A physical repeat
    # of a missing front is a different branch. All three D omissions and
    # the independent H report remain payable even in the former branch.
    if (opt.get("reserve_terminal_order") and repeat is None
            and not (local_detail and order[-1] in positives)):
        seconds+=p+a+2*c
        n+=1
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
    path=forward(state)
    released={k for k in state.order if state.facts.get(k) is True}
    owed=[detail(k) for k in reversed(state.order) if k in released and detail(k) not in state.facts]
    groups=packets(path)
    head=survey_time(groups,opt)
    end=h+p+a+2*c
    travel=(len(path)-1)*m+h
    cap=[0.,0.,0]
    count=0
    for bits in product((True,False),repeat=len(path)):
        positives={site for site,bit in zip(path,bits) if bit}
        for site in (None,)+path:
            seconds,body,n=inbound(state.order,positives|released,site,opt,state.facts,
                                   local_detail=state.local_detail)
            cap[0]=max(cap[0],head+seconds+end)
            cap[1]=max(cap[1],travel+body)
            cap[2]=max(cap[2],n+len(groups)+1)
            count+=1
    t,f,n=cap
    why=("requests" if n>state.sends else "time" if t>=state.remaining else
         "motion" if f>=state.motion_left else "covered")
    alternate=None
    if (why=="covered" and state.facts and opt.get("sweep_renew")
            and all(int(x[1:])<int(y[1:]) for x,y in zip(state.order,state.order[1:]))):
        # Price actual return visits while there is still ample time.
        # Reserve the larger bound and do not collect any redundant S
        # frames when all those visits fit.
        from .survey_reserve import reserve as revisit
        sp=revisit(state,opt,committed=True)
        if sp["ok"] and sp["packets"]==[list(row) for row in groups]:
            alternate=sp
            t=max(t,sp["seconds"])
            f=max(f,sp["motion"])
            n=max(n,sp["sends"])
    if perf_counter()-t0>opt["compute_ms"]/1000:
        why="calculation-limit"
    return dict(ok=why=="covered",why=why,seconds=t,motion=f,sends=n,
                mode="sweep",cases=count,packets=[list(row) for row in groups],owed=owed,
                first_bound=head,preserve=not bool(alternate),revisit=alternate,
                recover_fields=3,extra_confirmation=True)


def paid(state,opt,proof,*,packet,now,left,slots,pending=False,ready=0):
    """Check real budget on dispatch, after preparation, and again during work.

    'ready' counts the next pair's mandatory positions already reached.
    No service credit here, even if the response has partially elapsed.
    No prediction of how much preparation a future turn will take.
    """
    m,p,a,_,c=figures(opt)
    groups=proof["packets"]
    if (not proof.get("ok") or proof.get("mode")!="sweep" or not 0<=packet<len(groups)
            or tuple(v for g in groups for v in g)!=forward(state) or ready not in (0,1,2)
            or (ready and (not pending or packet+1>=len(groups)))
            or any(not isfinite(v) or v<0 for v in (now,left,slots))):
        return dict(ok=False,why="booking")
    stage=max(a,2*(m+p+c)+2*(p+c))+c
    t=proof["seconds"]-(m+p+c)-(p+c)*int(proof["preserve"])-packet*stage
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


def observed_prices(entries,opt):
    """Keep settled no-response costs out of successful service durations.

    Retain the full deadline count in the loss terms. An unbound or partial
    actual reply is always a veto. Static pairs are excluded from the mobile
    failure denominator.
    """
    ok=[]
    ended=mobile=0
    for v in entries:
        if (not isfinite(v["duration"]) or v["duration"]<=0 or len(set(v["sources"]))!=2):
            return None
        live=v.get("source_kind")=="returned-packet"
        mobile+=int(live)
        if (v.get("status")=="deadline" and opt.get("joint_deadline_risk") and live
                and v.get("returned") is False and v.get("binding") is None
                and not v["ok"] and 44.5<=v["duration"]<=45.5):
            ended+=1
        elif (v["ok"] and v.get("returned",True) and v.get("binding",True)
              and v.get("status","bound")=="bound"):
            ok.append(v)
        else:
            return None
    return ok,mobile,ended


def excess_risk(ordinary,lost,paired,expired,jobs):
    """Two deliberately separated scenarios; neither is a causal estimate.

    Model 1 charges a common outage, cancelling the benefit from fewer
    calls. Model 2 treats all observed packet failures as specific to that
    interface and compounds the observed dispatch risks separately.
    """
    if not expired:
        return 0.
    if not ordinary or not paired or not 0<=lost<=ordinary or not 0<=expired<=paired:
        return 1.
    return max(0.,(1.-lost/ordinary)**jobs-(1.-expired/paired)**(jobs//2))


def estimate(state,costs,opt,*,proof=None):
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
    path=forward(state)
    prior_observations=costs.prior.get("adjacent_surveys",[])
    minimum=max(3,opt["min_rows"])
    prices=observed_prices(prior_observations,opt)
    if not prices:
        return dict(reason="unsupported-pair")
    static,live,expired=prices
    if (len(static)<minimum or len(set(v["case"] for v in prior_observations))!=len(prior_observations)):
        return dict(reason="unsupported-pair")
    mobile=defaultdict(lambda:defaultdict(list))
    seen=lost=0
    # The third station of a six-bay visit already has two older photos.
    # Use the same attachment count for the alternative ordinary question.
    first=3 if state.facts else 2
    for r in costs.prior.get("mobile",[]):
        if r["role"]!="S" or r["n"] not in (first,3) or r["block"].endswith("/original"):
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
    blocks=[(median(v[first]),median(v[3])) for v in mobile.values() if v[first] and v[3]]
    if len(blocks)<minimum:
        return dict(reason="insufficient-history")
    if any(distance(costs.goals[x],costs.goals[y])>opt["leg_span"]
           for x,y in zip(path,path[1:])):
        return dict(reason="distant-stop")
    compute=opt["compute_ms"]/1000.
    extra=median(costs.shots)
    legs=[costs.travel(a,b)+extra for a,b in zip(path,path[1:])]
    if any(not isfinite(x) or x<=0 for x in legs+[extra]):
        return dict(reason="invalid-leg")
    prior=certificate(replace(state,sends=state.sends-1),path[1],costs,opt)
    # Leave out all pairs sharing one image, not just one result row.
    clocks=[mean(v["duration"] for v in static)]
    for source in {k for v in static for k in v["sources"]}:
        rest=[v["duration"] for v in static if source not in v["sources"]]
        if len(rest)<2:
            return dict(reason="insufficient-independent-views")
        clocks.append(mean(rest))
    spare=0. if proof and not proof["preserve"] else extra
    # A slow local service can slow both formats. Use a second scenario
    # in which the observed local shift affects the combined clock too.
    observed=[v for k,v in costs.feedback if k in state.order and k in state.facts]
    if any(not isfinite(x) or x<=0 for x in observed):
        return dict(reason="invalid-feedback")
    historical=median(v[1] for v in blocks)
    local=(historical*3+sum(observed))/(3+len(observed))
    values=[equal_return(path,legs,spare,t,max(clocks),prior["ok"]) for t in blocks]
    # One high-latency group cannot by itself force a recommendation.
    def low(x):
        return min(median(x),(sum(x)-max(x))/(len(x)-1))
    task=low([x[0] for x in values])
    optimistic=low([x[2] for x in values])
    combined=values[0][1]
    if observed:
        local_single,local_pair,local_ideal=equal_return(path,legs,spare,(local,local),
                        max(clocks)+max(0.,local-historical),prior["ok"])
        # Never let a single exceptionally slow local response force a merge.
        task=min(task,combined+local_single-local_pair)
        optimistic=min(optimistic,combined+local_ideal-local_pair)
    outage=max(costs.prior.get("entry_outage",0.),(lost+expired)/(seen+live) if expired else lost/seen)
    # Assume common service shocks, no benefit from fewer calls failing.
    # Any additional whole-sweep semantic risk pays the rest of the mission.
    risk=opt.get("sweep_extra_risk",0.)
    if not all(isfinite(x) and 0<=x<=1 for x in (risk,outage)):
        return dict(reason="unsupported-risk")
    fee=compute*(1+len(path))
    net=(task-combined)*(1-outage)-fee
    extra_loss=excess_risk(seen,lost,live,expired,len(path))
    shared=net-risk*state.remaining
    adverse=shared-extra_loss*state.remaining
    return dict(reason="matched",gain_s=min(shared,adverse),blocks=len(blocks),outages=lost,
            single_support=seen,attachments=first,local_count=len(observed),local_s=local,
            paired_expired=expired,paired_online=live,shared_gain_s=shared,specific_gain_s=adverse,
            assumption_sensitive=(shared>opt["margin"] and adverse<=opt["margin"]),
            loss_fraction=outage,extra_risk=risk,specific_risk=extra_loss,risk_delta=min(1.,extra_loss+risk),
            zero_gain_risk=net/state.remaining,break_even_risk=(net-opt["margin"])/state.remaining,
            first_overlap=prior["ok"],first_guard=prior["why"],single_s=task,pair_s=combined,
            working_legs=legs,spare_s=spare,fee_s=fee,clock_s=max(clocks),sources=len(static),
            ideal_async_s=optimistic,ideal_gain_s=(optimistic-combined)*(1-outage)-fee-(risk+extra_loss)*state.remaining)


def propose(state,costs,opt,method,can_redirect):
    start=perf_counter()
    if not can_redirect:
        return dict(selected="single",why="no-delegation",proof=dict(ok=False),compute_s=perf_counter()-start)
    proof=reserve(state,opt)
    path=forward(state)
    value={}
    answer=dict(at=state.at,selected="single",proof=proof,why=proof["why"])
    if proof["ok"]:
        if method=="without-history":
            yes=True
            answer["why"]="fixed-pipeline"
        elif method=="flexed":
            value=estimate(state,costs,opt,proof=proof)
            yes=(value["reason"]=="matched" and value["gain_s"]>opt["margin"]
                 and value["risk_delta"]<=opt.get("sweep_risk_limit",0.))
            answer.update(value=value,why="empirical-pipeline" if yes else
                          value["reason"] if value["reason"]!="matched" else
                          "deadline-sensitive" if value.get("assumption_sensitive") else
                          "extra-risk" if value.get("risk_delta",0)>opt.get("sweep_risk_limit",0.) else "preserve")
        else:
            yes=False
        if yes:
            answer.update(selected="combine",target=path[1],next_site=path[2])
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
