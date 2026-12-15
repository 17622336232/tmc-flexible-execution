"""Preserve a serial fallback when delaying one eligible survey request.

Admission never consumes a future label. A first failed paired *reading*
can fall back to separate visits. A transport outage remains terminal.
"""
from collections import defaultdict
from itertools import product
from statistics import mean,median
from time import perf_counter

from .inbound import chain,hops,tail_order,completion_routes
from .mobile import distance


def frontier(state):
    """Material order comes from the live proposal. Require a common third stop."""
    active=[k for k in state.order if k not in state.facts]
    if (not state.shutter or len(active)<3 or len(active)>6 or len(set(state.order))!=len(state.order)
            or any(not k.startswith("S") for k in active)):
        return ()
    return tuple(active)


def serial_capacity(s,options,*,sent=False):
    """A joint upper schedule for both the before-request and waiting boundaries.

    Reserve two unreadable fields, including both independent fresh visits,
    plus one ordinary recovery and a final response after returning home.
    """
    forward=frontier(s)
    if (not forward or s.at!=forward[int(sent)] or
            any(hops(a,b)!=1 for a,b in zip(forward[:2],forward[1:3]))):
        return dict(ok=False,why="no-common-prefix")
    m,p,a,h,c=[options[v+"_bound"] for v in ("move","photo","service","home","check")]
    leg=m+p+c
    # First photos are already bound at the second boundary. Both possible
    # arrival positions have a return of at most two adjacent legs to S1.
    physical=int(not sent)*leg
    prefix=physical+max(max(0.,a-s.age),leg)+c
    retreat=max(hops(k,forward[0]) for k in forward[1:3])
    time=prefix+retreat*(m+c)+p+c
    motion=(int(not sent)+1+retreat)*m
    requests=int(not sent)
    # Ignore any successes in the paired reply for this resource witness.
    # A first unreadable exposure must not let the other obligation vanish.
    t0,f0,n0=chain(forward,options,in_flight=False)
    # Adjacent D transfers can require the aligned front in both directions.
    time+=t0+4*(m+c)+2*p+a+2*c+h+p+a+2*c
    motion+=f0+4*m+h
    requests+=n0+2
    totals=[]
    for bits in product((False,True),repeat=len(forward)):
        revealed=dict(zip(forward,bits))
        nominal=tail_order(s,revealed,forward)
        choices=(completion_routes(forward[-1],nominal,s.local_detail)
                 if options.get("reserve_terminal_order") else ((nominal,0),))
        for inbound,record in choices:
            legs=hops(forward[-1],inbound[0]) if inbound else 0
            t,f,n=chain(inbound,options,in_flight=False)
            totals.append((time+legs*(m+c)+(p if inbound else 0.)+t+record*(p+a+2*c),
                           motion+legs*m+f,requests+n+record))
    upper,travel,calls=map(max,zip(*totals))
    why=("requests" if calls>s.sends else "motion" if travel>=s.motion_left else
         "time" if upper>=s.remaining else "covered")
    return dict(ok=why=="covered",why=why,seconds=upper,motion=travel,sends=calls,
                branches=len(totals),bound_route=list(forward),recover_both=True)


def capacity(s,options,*,sent=False,unanswered=(),committed=False):
    """First use the old recovery. Try a different continuation on rejection."""
    from .survey_reserve import reserve
    if unanswered or committed:
        if not options.get("packet_reserve"):
            return dict(ok=False,why="no-commitment")
        return reserve(s,options,sent=sent,unanswered=unanswered,committed=committed)
    prior=serial_capacity(s,options,sent=sent)
    if (not options.get("packet_reserve") or prior["ok"]
            or prior["why"] not in ("requests","motion","time")):
        return prior
    alt=reserve(s,options,sent=sent)
    if alt["ok"]:
        return dict(alt,serial=prior)
    return dict(prior,alternative=alt)


def estimate(s,costs,opt):
    """Compare at the next common arrival with both answers received.

    At that point both continuations have the same required surveys, camera
    pose and released actions conditional on each outcome. Reserve the next
    *unconditional* movement on both routes. This is an empirical comparison
    for the calibrated fixed settings, not a distributional guarantee.
    """
    forward=frontier(s)
    if not forward:
        return dict(reason="scope")
    a,b,k=forward[:3]
    service=costs.prior.get("mobile",[])
    static=costs.prior.get("adjacent_surveys",[])
    if (len(static)<opt["min_rows"] or any(not r["ok"] or r["duration"]<=0 for r in static)
            or any(type(r.get("case")) not in (str,int) for r in static)
            or len({r["case"] for r in static})!=len(static)):
        return dict(reason="unsupported-pair")
    ordinary=defaultdict(list)
    excluded=0
    dropped=deadlines=0
    for r in service:
        if r["role"]!="S" or r["n"]!=s.images:
            continue
        if r["status"]=="network_error" and r["outcome"] is None:
            # Settled no-response disconnect. Do not price it as a fast
            # successful read or create an incentive to combine jobs.
            dropped+=1
            continue
        if (opt.get("count_deadlines") and r["status"]=="timeout"
                and r["outcome"] is None and 44.5<=r["duration"]<=45.5):
            # The same dispatch outage is charged to both schedules. Do not
            # let an interrupted single turn make merging look faster.
            deadlines+=1
            continue
        if r["status"]!="complete":
            return dict(reason="uncertain-single")
        # The native control prompt still contributes to the failure
        # veto above. Do not use its longer normal reply time to predict
        # a single reading by the enhanced controller.
        if opt.get("comparable_reader") and r["block"].endswith("/original"):
            excluded+=1
            continue
        ordinary[r["block"]].append(r["duration"])
    if len(ordinary)<max(2,opt["min_rows"]):
        return dict(reason="no-role-clocks")
    # The input size is unchanged. Unknown pictures are never substituted
    # for the second body segment or for an additional conditional close-up.
    overhead=opt["compute_ms"]/1000
    photo=median(costs.shots)
    t1=costs.travel(a,b)+photo+overhead
    t2=costs.travel(b,k)+photo+overhead
    if max(distance(costs.goals[x],costs.goals[y]) for x,y in ((a,b),(b,k)))>opt["leg_span"]:
        return dict(reason="distant-stop")
    # Give the immediate reference both overlaps even on brief services.
    def separate(t,u):
        return max(t,t1)+max(u,t2)
    def combined(t):
        return t1+max(t,t2)
    source_scores=[]
    for rows in ordinary.values():
        source_scores.append(mean(separate(x,y) for x,y in zip(rows,rows[1:]))
                              if len(rows)>1 else separate(rows[0],rows[0]))
    # The last observed same-role clocks may disagree with the full history.
    med=median([t for v in ordinary.values() for t in v])
    local=[v for site,v in costs.feedback if site.startswith("S")]
    speed=(3*med+sum(local))/(3+len(local))
    single_prices=[mean(source_scores),separate(med,med),separate(speed,speed)]
    single_prices.append((sum(source_scores)-max(source_scores))/(len(source_scores)-1))
    # Each original view can be in two adjacent pairs. Drop all uses together.
    visible=sorted({key for row in static for key in row["sources"]})
    paired=[mean(combined(row["duration"]) for row in static)]
    for key in visible:
        remaining=[combined(row["duration"]) for row in static if key not in row["sources"]]
        if len(remaining)<2:
            return dict(reason="no-stable-pair-support")
        paired.append(mean(remaining))
    # Charge shared outages to both strategies. Do not infer a low failure
    # rate from ten overlapping fields of a single archived row.
    gross=min(single_prices)-max(paired)
    outage=costs.prior.get("entry_outage",0.)
    # Estimate exposure to additional failed readings under the observed
    # role-specific support. Any incomplete result above already vetoes the
    # proposal. An unmeasured semantic error is not guaranteed impossible.
    failures=sum(not v["ok"] for v in static)/len(static)
    single=[r for r in service if r["role"]=="S" and r["n"]==s.images]
    outage=max(outage,(dropped+deadlines)/len(single))
    per_call=(sum(r["status"] not in ("complete","network_error") for r in single)-deadlines)/len(single)
    change=(1-outage)*(failures-(1-(1-per_call)**2))
    return dict(reason="matched",gain_s=gross*(1-outage)-overhead,
                group_floor=min(single_prices),pair_upper=max(paired),legs=[t1,t2],
                joint_support=len(static),distinct_sources=len(visible),blocks=len(ordinary),
                ordinary_support=sum(map(len,ordinary.values())),different_reader=excluded,
                probability_shared_outage=outage,disconnected=dropped,deadlines=deadlines,risk_delta=change,
                assumption="Same outage shock. Recoverable omissions budgeted separately.")


def unpriced_return(s,costs,opt):
    """Cost of losing the common continuation after a new positive.

    Without delegation, GPT may request an immediate visit to either newly
    released detail. Charge the adverse route at a historical upper trigger
    fraction. Enumerating both positives and every later pattern here is a
    stress test, not a forecast that the robot knows any current outcome.
    """
    from dataclasses import replace
    from .mobile import detail
    from .recourse import paths,timing,itinerary,evaluate
    known=costs.prior["triggers"]
    total=sum(known.values())
    support=timing(costs,s.images,opt["min_rows"])
    if not total or not support:
        return dict(reason="no-return-support")
    a,b,k=frontier(s)[:3]
    upper=1-known["negative"]/total
    mobile=costs.prior.get("mobile",[])
    shells=[r for r in mobile if r["role"]=="S" and r["n"]==s.images]
    if shells:
        upper=max(upper,1-sum(v["outcome"] is False for v in shells)/len(shells))
    shot=median(costs.shots)
    penalty=0.
    count=0
    for v,w in ((True,False),(False,True),(True,True)):
        reached=replace(s,at=k,facts=dict(s.facts,**{a:v,b:w}),sends=s.sends-1)
        for condition in paths(reached):
            for origin in (a,b):
                if not reached.facts[origin]:
                    continue
                goal=detail(origin)
                later=itinerary(reached,goal,costs,opt,condition,"later",shot)
                for mode in ("joint","separate"):
                    immediate=itinerary(reached,goal,costs,opt,condition,mode,shot)
                    for clocks in {support["median"],support["local"]}:
                        expense=evaluate(immediate,clocks)[0]-evaluate(later,clocks)[0]
                        penalty=max(penalty,expense)
                        count+=1
    # Union probability, no assumption of independent triggers. Repeated
    # work is charged once on a branch where both released at the same time.
    p=min(1.,2*upper)
    return dict(reason="matched",branches=count,max_return_excess_s=penalty,
                positive_stress=p,charge_s=p*penalty)


def select(s,costs,opt,method,*,recovery=None,can_redirect=False):
    started=perf_counter()
    missing=recovery["unanswered"] if recovery else ()
    committed=bool(recovery and recovery.get("committed"))
    proof=capacity(s,opt,unanswered=missing,committed=committed)
    choice=dict(selected="single",at=s.at,why="joint-"+proof["why"],proof=proof)
    if proof["ok"] and recovery:
        forward=tuple(k for k in s.order if k not in s.facts)[len(missing):]
        if ((missing or committed) and forward==recovery["forward"] and len(forward)>=2
                and method in ("flexed","without-history")):
            choice.update(selected="combine",why="conditional-recovery",target=forward[1],
                          next_site=forward[2] if len(forward)>2 else None)
        else:
            choice["why"]="stale-recovery"
    elif proof["ok"]:
        a,b,k=frontier(s)[:3]
        choice.update(target=b,next_site=k)
        if method=="without-history":
            choice.update(selected="combine",why="fixed-legal")
        elif method=="flexed":
            value=estimate(s,costs,opt)
            if opt.get("comparable_reader"):
                mixed=estimate(s,costs,dict(opt,comparable_reader=False))
                choice["mixed_support"]=mixed
                if mixed["reason"]!="matched":
                    value=dict(reason="unsupported-mixed")
                elif value["reason"]=="matched":
                    value=dict(value,matched_gain_s=value["gain_s"],
                              gain_s=min(value["gain_s"],mixed["gain_s"]),
                              risk_delta=max(value["risk_delta"],mixed["risk_delta"]))
            choice["value"]=value
            if value["reason"]=="matched":
                if value["gain_s"]>opt["margin"] and value["risk_delta"]<=0:
                    choice.update(selected="combine",why="paired-bound")
                    if opt.get("packet_routing") and not can_redirect:
                        adjustment=unpriced_return(s,costs,opt)
                        choice["return_stress"]=adjustment
                        if adjustment["reason"]!="matched":
                            choice.update(selected="single",why=adjustment["reason"])
                        else:
                            value["after_return_s"]=value["gain_s"]-adjustment["charge_s"]
                            if value["after_return_s"]<=opt["margin"]:
                                choice.update(selected="single",why="return-risk")
                else:
                    choice["why"]="preserve"
            else:
                choice["why"]=value["reason"]
    choice["compute_s"]=perf_counter()-started
    if choice["compute_s"]>opt["compute_ms"]/1000:
        choice.update(selected="single",why="calculation-limit")
    return choice


def overlap(s,expected,opt,*,unanswered=(),committed=False):
    """Recheck the original commitment after a real, dual-image dispatch."""
    start=perf_counter()
    proof=capacity(s,opt,sent=True,unanswered=unanswered,committed=committed)
    forward=tuple(k for k in s.order if k not in s.facts)[len(unanswered):]
    answer=dict(at=s.at,proof=proof,age=s.age,selected="wait",why="joint-"+proof["why"],
                pending=s.work(),unpaid_seconds=s.remaining)
    if proof["ok"] and len(forward)>=3 and tuple(forward[:3])==tuple(expected):
        answer.update(selected="defer",target=forward[2],why="paired-common-survey")
    elif proof["ok"]:
        answer["why"]="no-further-common-survey"
    answer["compute_s"]=perf_counter()-start
    if answer["compute_s"]>opt["compute_ms"]/1000:
        answer.update(selected="wait",why="calculation-limit")
    return answer
