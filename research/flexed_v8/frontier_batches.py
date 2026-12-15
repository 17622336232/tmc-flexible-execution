"""Choose an ordering of survey requests on a single observed line.

The current and all earlier permissions are inputs from the controller. A
proposal encodes the partitions to try, not any expected survey answer.
A spare is a fresh, unsent exposure. Conservatively retain all such charges.
"""
from itertools import product
from math import isfinite
from time import perf_counter

from .sweep import figures,inbound,forward


def plans(n,maximum=3):
    if n==0:
        yield ()
    for size in range(1,min(n,maximum)+1):
        for tail in plans(n-size,maximum):
            yield (size,)+tail


def scope(s,opt):
    if (not opt.get("flexible_width") or not opt.get("retained_sources") or
            not s.shutter or s.age!=0 or not 3<=len(s.order)<=6 or not s.order
            or any(not isfinite(v) or v<=0
                 for v in (s.sends,s.remaining,s.motion_left,*figures(opt)))):
        return False
    conventional=tuple("S"+str(i+1) for i in range(len(s.order)))
    if s.order not in (conventional,conventional[::-1]):
        return False
    if not s.facts:
        return s.at==s.order[0]
    if not opt.get("resume_width"):
        return False
    # A late grant may arrive after an arbitrary settled prefix. No
    # holes and no evidence for a D that has not been released.
    path=forward(s)
    prior=s.order[:len(s.order)-len(path)]
    if len(path)<2 or path[0]!=s.at or path!=s.order[len(prior):] or not prior:
        return False
    if any(type(s.facts.get(k)) is not bool for k in prior):
        return False
    ids={"D"+k[1:] for k in prior if s.facts[k]}
    return all(k in ids and isinstance(v,str) and v.strip() for k,v in s.facts.items() if k not in prior)


def continuation(s,opt):
    """Charge every branch, including the group that may need a fresh revisit.

    One ordinary omission gets an unissued backup. With three missed fields
    there can be at most one prior site where that backup was itself
    unanswered. Give that site a physical return in the inbound plan.
    """
    path=forward(s)
    m,p,a,h,c=figures(opt)
    if a<3*(p+c):
        return None
    paid=[0.,0.,0]
    count=0
    alternatives=getattr(s,"collective_tails",())
    possibilities=alternatives or tuple({k for k in s.order if s.facts.get(k) is True}
                     |{k for k,value in zip(path,pattern) if value}
                     for pattern in product((False,True),repeat=len(path)))
    for current in possibilities:
        for loss in (None,)+path:
            if alternatives:
                # A missing measurement must be acquired before any detail.
                from .collective import verified_suffix
                t,f,q=verified_suffix(s.order,current,loss,opt,s.local_detail)
            else:
                t,f,q=inbound(s.order,current,loss,opt,s.facts,local_detail=s.local_detail)
            paid[0]=max(paid[0],t+h+p+a+2*c)
            paid[1]=max(paid[1],f+h)
            paid[2]=max(paid[2],q+1)
            count+=1
    bound=dict(seconds=paid[0],motion=paid[1],sends=paid[2],cases=count)
    if opt.get("reserve_terminal_order"):
        bound.update(complete_front_record=True,local_detail=s.local_detail,order_turn_s=p+a+2*c)
    return bound


def shape(s,opt,widths,rest,*,whole=False):
    """A single schedule pays for all flight, camera, service and recovery.

    A group of size 1 can issue immediately with the already available
    exposure. At most two held fronts, the departure view and the current
    front are ever passed. For the next group, collect the current spare
    then move and collect a primary and a spare except at its last stop.
    """
    path=forward(s)
    maximum=4 if whole and tuple(widths)==(4,) and len(path)==4 else 3
    if (not rest or not widths or any(type(x) is not int or not 1<=x<=maximum for x in widths)
            or sum(widths)!=len(path)):
        return dict(ok=False,why="invalid-partition")
    m,p,a,h,c=figures(opt)
    leg=m+p+c
    spare=p+c
    initial=(widths[0]-1)*(leg+spare)
    stages=[]
    groups=[]
    stop=0
    for index,size in enumerate(widths):
        groups.append(list(path[stop:stop+size]))
        stop+=size
        next_width=widths[index+1] if index+1<len(widths) else 0
        camera=next_width*(leg+spare) if next_width else spare
        stages.append(max(a,camera)+c)
    front=initial+sum(stages)
    t=front+rest["seconds"]
    f=(len(path)-1)*m+rest["motion"]
    q=len(widths)+rest["sends"]
    why=("requests" if q>s.sends else "time" if t>=s.remaining else
         "motion" if f>=s.motion_left else "covered")
    return dict(ok=why=="covered",why=why,seconds=t,motion=f,sends=q,
         mode="variable-fronts",cases=rest["cases"],packets=groups,initial_s=initial,
         owed=[k for k in s.work() if k.startswith("D")],
         stage_s=stages,first_bound=front,tail=rest,extra_confirmation=True,
         recover_fields=3,preserve=True)


def catalogue(s,opt,maximum=3):
    if not scope(s,opt) or maximum not in (1,2,3):
        return []
    back=continuation(s,opt)
    if not back:
        return []
    return [shape(s,opt,w,back) for w in plans(len(forward(s)),maximum)]


def due(proof,opt,i,*,remaining,motion,slots,pending=False,carried=None,secured=False):
    """Recheck immediately before dispatch or when preparing a new group.

    'carried' is the actual length of the next already observed prefix.
    Do not grant time for uncollected shutters or assume fast future service.
    """
    groups=proof["packets"]
    m,p,a,h,c=figures(opt)
    if (not proof["ok"] or type(i) is not int or i<0 or i>=len(groups)
            or any(not isfinite(x) or x<0 for x in (remaining,motion,slots))
            or carried is not None and (pending or type(carried) is not int or not 0<=carried<=len(groups[i]))):
        return dict(ok=False,why="booking")
    rem=proof["tail"]
    t=rem["seconds"]+sum(proof["stage_s"][i:])
    f=rem["motion"]+sum(len(v) for v in groups[i+1:])*m
    q=rem["sends"]+len(groups)-i-int(pending)
    if carried is not None:
        todo=len(groups[i])-carried
        # Last prior group must have its spare or be already answered.
        # Of these next views, all but the last need spares before moving.
        extra=max(0,todo-1)+int(bool(carried) and todo>0 and not secured)
        t+=todo*(m+p+c)+extra*(p+c)
        f+=todo*m
    why=("requests" if q>slots else "time" if t>=remaining else "motion" if f>=motion else "covered")
    return dict(ok=why=="covered",why=why,seconds=t,motion=f,sends=q)


def forecast(pattern,arrivals,exposures,service,*,fixed_setup=0.):
    """Event simulation up to the last exterior reply. Does not value IDs.

    arrivals contains the intervals between first exposures, each already
    including photography. 'service' supplies a clock for each request form.
    Movement and shutter are serial, but may overlap a single pending read.
    """
    if (sum(pattern)!=len(exposures) or len(arrivals)!=len(exposures)-1 or
            any(x not in (1,2,3) for x in pattern) or not pattern):
        raise ValueError("Mismatched front order")
    if (not isfinite(fixed_setup) or fixed_setup<0 or
            any(not isfinite(x) or x<=0 for x in (*arrivals,*exposures))):
        raise ValueError("Invalid body time")
    taken=0
    t=0.
    wait=0.
    end=0.
    durations=[]
    for i,n in enumerate(pattern):
        final=taken+n
        # First frame of the first question is already in hand.
        while taken<final:
            if taken>0:
                t+=arrivals[taken-1]
            if taken+1<final:
                t+=exposures[taken]
            taken+=1
        wait+=max(0.,end-t)
        t=max(end,t)+fixed_setup
        duration=service(i,n)
        if not isfinite(duration) or duration<=0:
            raise ValueError("Unpriced request")
        end=t+duration
        durations.append(duration)
        t+=exposures[taken-1]
    wait+=max(0.,end-t)
    return dict(seconds=max(end,t),blocking=wait,service=sum(durations),
                overlap=sum(durations)-wait,extra_exposure=sum(exposures),sends=len(pattern))
def valuation(s,costs,opt,rows,*,screened=False):
    """Price only the re-scheduled prefix. Same reverse tour is conditional.

    Compare against a legal single reader with all adjacent overlap except
    a first departure that lacks a resource witness. Give that reference
    its historical final return credit, including imperfect transfers.
    """
    from collections import defaultdict
    from dataclasses import replace
    from statistics import median,mean
    from .mobile import certificate,distance
    from .sweep import observed_prices
    if opt.get("symmetric_packets") and not screened:
        from .packet_risk import adjust
        return adjust(s,costs,opt,rows)
    history=costs.prior
    minimum=max(4,opt["min_rows"])
    ordinary=defaultdict(lambda:defaultdict(list))
    failure=seen=0
    for event in history.get("mobile",()):
        if event["role"]!="S" or event["block"].endswith("/original") or event["n"] not in (2,3):
            continue
        seen+=1
        if not isfinite(event["duration"]) or event["duration"]<=0:
            return []
        if event["status"] in ("timeout","network_error"):
            failure+=1
            continue
        if event["status"]!="complete" or type(event["outcome"]) is not bool:
            return []
        ordinary[event["block"].split("/")[0]][event["n"]].append(event["duration"])
    pairs=observed_prices(history.get("adjacent_surveys",()),opt)
    triads=history.get("triple_surveys",())
    if (not pairs or len(triads)<minimum or not costs.shots or
        any(len(set(q["sources"]))!=3 or not q.get("ok") or
            not isfinite(q["duration"]) or q["duration"]<=0 for q in triads)):
        return []
    fixed,online,expired=pairs
    if len(fixed)<minimum:
        return []
    credit=defaultdict(list)
    from .role_timing import clock_source
    width_source=clock_source(s,costs,opt)
    for q in history.get("last_front_overlap",()):
        if q["count"]!=width_source:
            continue
        if not 0<=q["overlap_s"]<=q["duration"] or not isfinite(q["duration"]):
            return []
        credit[q["group"]].append(q["overlap_s"])
    # A whole-row comparison cannot release a detail or home before
    # the final count. Previous tasks' early return legs are infeasible
    # here, for every controller, even with the same camera and distances.
    credits=[mean(v) for v in credit.values()]
    if getattr(s,"collective_tails",()):
        last=0.
    elif len(credits)<minimum:
        return []
    else:
        last=max(mean(credits),(sum(credits)-min(credits))/(len(credits)-1))
    path=forward(s)
    shot=median(costs.shots)
    legs=[(costs.front_duration(a,b,minimum) if opt.get("measured_front_cost")
           else costs.travel(a,b))+shot for a,b in zip(path,path[1:])]
    if (not shot>0 or any(not isfinite(x) or x<=0 for x in legs)
            or any(distance(costs.goals[a],costs.goals[b])>opt["leg_span"] for a,b in zip(path,path[1:]))):
        return []
    baseline=certificate(replace(s,sends=s.sends-1),path[1],costs,opt)
    prices={}
    for block,vs in ordinary.items():
        if not vs[2] or not vs[3]:
            continue
        other=median(vs[3])
        first=other if s.facts else median(vs[2])
        # No reason to count the last flight if its entire time exceeds
        # the duration of the last model call.
        full=sum(max(x,first if j==0 else other) for j,x in enumerate(legs))+other
        prices[block]=(first,other,full-min(other,last),
                       full-min(other,last)+(0 if baseline["ok"] else min(first,legs[0])))
    if len(prices)<minimum:
        return []
    pool={2:max(v["duration"] for v in fixed),3:max(v["duration"] for v in triads)}
    def low(d):
        return min(median(d),(sum(d)-max(d))/(len(d)-1))
    def multiplier(k):
        # No presumed reliability gain from fewer calls. Charge an
        # additional packet-specific interruption when actually observed.
        return (1.-expired/online if k==2 and online else (1.-failure/seen)**k)
    outage=max(history.get("entry_outage",0.),(failure+expired)/(seen+online))
    if not 0<=outage<=1:
        return []
    risk=opt.get("front_extra_risk",0.)
    if not isfinite(risk) or not 0<=risk<=1:
        return []
    result=[]
    for proof in rows:
        if not proof["ok"] or not any(len(v)>1 for v in proof["packets"]):
            continue
        sizes=tuple(map(len,proof["packets"]))
        advantage=[]
        ideal=[]
        observed=[]
        multiplier_plan=1.
        for v in sizes:
            multiplier_plan*=multiplier(v)
        loss=max(0.,(1.-failure/seen)**len(path)-multiplier_plan)
        if loss<1e-12:
            loss=0.
        for x,y,full,ordinary_value in prices.values():
            value=forecast(sizes,legs,[shot]*len(path),
                          lambda i,k:(x if i==0 else y) if k==1 else pool[k])["seconds"]
            observed.append(value)
            advantage.append(ordinary_value-value)
            ideal.append(full-value)
        fee=opt["compute_ms"]/1000.*(len(sizes)+len(path))
        net=low(advantage)*(1-outage)-fee
        clock_only=low(ideal)*(1-outage)-fee
        cross=1.
        for v in sizes:
            cross*=(1.-expired/online if v>=2 and online else multiplier(v))
        pooled=max(0.,(1.-failure/seen)**len(path)-cross)
        delta=min(1.,max(loss,pooled if opt.get("pool_group_outages") else 0.)+risk)
        # The old auxiliary opportunity at S1 cannot be awarded a second
        # time when comparing to a controller that already has it.
        result.append(dict(widths=list(sizes),orders=len(prices),worst_clock_s=pool,
            price_s=median(observed),opening_already_available=baseline["ok"],
            terminal_credit_s=last,shared_s=net,ideal_s=clock_only,applied_cost_s=fee,
            gap_threshold=(net-opt["margin"])/s.remaining,shared_interruption=outage,
            mobile_triples=sum(v.get("source_kind")=="returned-packet" for v in triads),
            assumption="No measured additional triple loss, fixed return itinerary. No population guarantee.",
            risk_delta=delta,gain_s=net-delta*s.remaining,shared_width_stress_s=net-pooled*s.remaining,
            cross_width_risk=pooled))
    if opt.get("ordered_services"):
        from .role_timing import adjust
        return adjust(s,costs,opt,result,legs,shot)
    return result


def detail_bridge(state,costs,opt,plans):
    """Prove one required *future* pair without releasing either identifier.

    One ordinary packet remains. The existing certificate is short one
    request only if every remaining front turns positive, none was omitted,
    and the last response contains records but no next flight. All other
    outcomes keep the old serial return and all three repairs. Enumerate the
    two possible pair positions, remaining consent and separate home turn.
    This local calculation cannot change the ledger or issue an action.
    """
    from dataclasses import replace
    from .mobile import distance
    from .detail_pair import layouts,witness,required_pairs
    path=forward(state)
    n=len(path)
    if (not opt.get("reserve_terminal_order") or not opt.get("guarded_detail_route")
            or not opt.get("pair_details") or n not in (2,3) or state.local_detail
            or not opt.get("multi_detail") and n>2 or state.work()!=list(path)
            or state.sends!=n+5 or any(v["ok"] for v in plans)):
        return None
    packet=next((v for v in plans if len(v["packets"])==1),None)
    if (not packet or packet["why"]!="requests" or packet["sends"]!=state.sends+1
            or not packet["tail"].get("complete_front_record")
            or packet["recover_fields"]!=3 or not packet["extra_confirmation"]):
        return None
    due=tuple("D"+k[1:] for k in reversed(path))
    goals=costs.goals
    if (any(k not in goals for k in due) or not opt.get("leg_span")
            or any(not 0<distance(goals[x],goals[y])<=opt["leg_span"]
                   for x,y in zip((path[-1],)+due,due))):
        return None
    # The only critical branch. These bits are hypothetical here. No
    # command uses this state, and no simulated fact is put in the proof.
    all_hit=dict(state.facts,**{k:True for k in path})
    m,p,a,_,c=figures(opt)
    order_cost=p+a+2*c
    first_move=m+p+c
    tail=replace(state,at=due[0],facts=all_hit,images=3,sends=state.sends-2,
           remaining=state.remaining-packet["first_bound"]-order_cost-first_move,
           motion_left=state.motion_left-(n-1)*m-m)
    # Use the same reliability and direct-span gate as the real executor at
    # the last pair. If the first member was read alone, its time and motion
    # are charged below by the three-site witness.
    final=replace(tail,at=due[-2],order=path[:2],facts={k:True for k in path[:2]},sends=5)
    pair=witness(final,(due[-2:],),opt)
    if not required_pairs(final,costs,opt,pair,None):
        return None
    options=[witness(tail,groups,opt) for groups in layouts(due) if len(groups)==n-1]
    if not options or any(not q["ok"] for q in options):
        return None
    cap=packet["tail"]
    # Preserve even the former serial time and movement maxima. The
    # pair can save a slot but may use *more* motion during a repair.
    reserve=dict(cap,seconds=max(cap["seconds"],order_cost+first_move+max(q["seconds"] for q in options)),
          motion=max(cap["motion"],m+max(q["motion"] for q in options)),sends=cap["sends"]-1,
          conditional_pair=True,serial_slots=cap["sends"],detail_partitions=len(options))
    revised=shape(state,opt,(n,),reserve)
    if revised["ok"]:
        return revised
    return None


def propose(s,costs,opt,method,authorized,*,released_pair=False):
    tick=perf_counter()
    choice=dict(selected="single",why="no-scope",at=s.at,proof=dict(ok=False))
    if authorized and method in ("without-history","flexed") and scope(s,opt):
        all_plans=catalogue(s,opt)
        feasible=[p for p in all_plans if p["ok"] and any(len(g)>1 for g in p["packets"])]
        choice.update(why="joint-budget",examined=len(all_plans),supported=len(feasible))
        selected=None
        if (not feasible and released_pair and opt.get("link_detail_capacity")):
            selected=detail_bridge(s,costs,opt,all_plans)
            if selected:
                choice.update(why="conditional-detail-reserve",supported=1)
        if feasible and method=="without-history":
            # Strong fixed grouping: minimize requests, then the fully
            # protected time. Do not remove a grouping from this reference.
            if opt.get("earliest_group"):
                # Spend the first request as soon as feasible. Among ties
                # retain the largest following work window and fewest calls.
                selected=min(feasible,key=lambda x:(x["initial_s"],x["sends"],x["seconds"],
                                -len(x["packets"][1]) if len(x["packets"])>1 else 0))
                choice["why"]="first-ready-group"
            else:
                selected=min(feasible,key=lambda x:(x["sends"],x["seconds"],x["initial_s"]))
                choice["why"]="fewest-front-requests"
        elif feasible:
            values=valuation(s,costs,opt,feasible)
            choice.update(estimates=values,why="insufficient-support" if not values else "preserve")
            candidates=[v for v in values if v["gain_s"]>opt["margin"] and v["risk_delta"]<=0.]
            if candidates:
                winner=max(candidates,key=lambda v:(v["gain_s"],-len(v["widths"])))
                selected=next(p for p in feasible if list(map(len,p["packets"]))==winner["widths"])
                choice.update(value=winner,why="measured-front-schedule")
        if selected:
            choice.update(selected="combine",target=forward(s)[1],proof=selected)
    choice["compute_s"]=perf_counter()-tick
    if choice["compute_s"]>opt["compute_ms"]/1000.:
        choice.update(selected="single",why="calculation-limit")
    return choice


def resumed(s,opt,group,carried,reserved):
    """Fully price a return to the first unresolved S before observing again.

    At this boundary the vehicle is back at the first site. Zero retained
    images requires a new current shutter. An unasked primary does not
    substitute for its spare. A prefix of two paid sites saves one leg
    only if the next direct departure is independently admitted.
    """
    if (not scope(s,opt) or len(group) not in (2,3) or tuple(group)!=tuple(forward(s))
            or type(carried) is not int or not 0<=carried<len(group)
            or not set(reserved)<=set(group[:carried])
            or not set(group[:max(0,carried-1)])<=set(reserved)
            or carried>=2 and group[carried-1] not in reserved):
        return []
    rest=continuation(s,opt)
    if not rest:
        return []
    proof=shape(s,opt,(len(group),),rest)
    m,p,a,h,c=figures(opt)
    todo=len(group)-max(1,carried)
    fresh=int(carried==0)
    spares=len(group)-1-len(reserved)
    initial=todo*(m+p+c)+(fresh+spares)*(p+c)
    front=initial+sum(proof["stage_s"])
    seconds=front+rest["seconds"]
    motion=todo*m+rest["motion"]
    if proof["sends"]>s.sends or seconds>=s.remaining or motion>=s.motion_left:
        return []
    return [dict(proof,ok=True,why="covered",initial_s=initial,first_bound=front,seconds=seconds,
                 motion=motion,carried=carried,reserved=sorted(reserved),new_shutters=todo+fresh+spares)]
