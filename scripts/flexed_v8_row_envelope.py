"""Independent timing bound for a mandatory sweep followed by a release barrier.

This is an evaluator for fixed *public* action orders, never a robot input.
The outer sweep cannot launch a detail action. It can send any of the
already acquired views at a stationary boundary. No partial width is
assumed to have the real accuracy of an observed service. The emulator
specifies all prices. Controller calls and terminal return are still paid.
"""
from functools import lru_cache
from itertools import permutations
from math import isfinite

from scripts.flexed_v8_stage_control import PHASES
from scripts.flexed_v8_scalar_control import DUOS

SITES=("S1","S2","S3","S4")


def service(profile,width):
    if not 1<=width<=4:
        raise ValueError("Unsupported group")
    if width==2:
        return DUOS[profile]
    pair=PHASES[profile]
    return pair[:2] if width==1 else pair[2:]


def schedules(actions):
    """Every precommitted upload placement, without knowing the clock."""
    ready=[i+1 for i,(_,credit) in enumerate(actions) if credit]
    def visit(prefix,first,used):
        if used==len(ready):
            yield prefix
            return
        for n in range(1,len(ready)-used+1):
            for pos in range(max(first,ready[used+n-1]),len(actions)+1):
                yield from visit(prefix+((pos,n),),pos,used+n)
    yield from visit((),0,0)


def explicit(actions,schedule,profile,indirect=()):
    """Independent absolute-time check of the dynamic program."""
    robot=slot=0.
    acquired=issued=0
    j=0
    for i,(duration,earned) in enumerate(actions,1):
        if i-1 in indirect:
            robot=max(robot,slot)
        robot+=duration
        acquired+=earned
        while j<len(schedule) and schedule[j][0]==i:
            width=schedule[j][1]
            if width>acquired-issued:
                raise ValueError("Sending a future image")
            issued+=width
            t,w=service(profile,width)
            sent=max(robot,slot)
            robot,slot=sent+w,sent+t
            j+=1
    if issued!=acquired or j!=len(schedule):
        raise ValueError("Incomplete fixed schedule")
    return max(robot,slot)


def fixed(index,price="median_s"):
    """Uniform prior over five virtual clock settings. No claim of optimal
    state feedback after the first delivery or about measured latencies.
    """
    from statistics import mean
    a,coverage,indirect=series(index,"warehouse","H",SITES,price)
    if not a:
        raise ValueError("No complete first sweep")
    proposals=list(schedules(a))
    results={h:[explicit(a,h,p,indirect) for p in PHASES] for h in proposals}
    for i,p in enumerate(PHASES):
        optimal=min(v[i] for v in results.values())
        if abs(optimal-best(a,p,indirect=indirect)[0])>1e-6:
            raise ValueError("Inconsistent timing minimum")
    for j,template in enumerate(sorted(proposals,key=lambda h:(mean(results[h]),len(h),h)),1):
        yield dict(clock=price,rank=j,support=coverage,policy=" ".join("%d+%d"%v for v in template),
                   mean_s=round(mean(results[template]),6),
                   **{p.replace("-","_"):round(t,6) for p,t in zip(PHASES,results[template])})


def best(actions,profile,*,widths=(1,2,3,4),indirect=()):
    """DP over action boundary, acquired pending photos and residual service.

    There is only one machine for service. A local upload blocks new
    physical work until written. A return needs no additional capacity.
    When pictures have matching fields and independent eligibility, the
    number waiting is sufficient for scheduling in this cost model.
    """
    if (any(earned not in (0,1) or not isfinite(t) or t<=0 for t,earned in actions)
            or sum(earned for t,earned in actions)>4 or profile not in PHASES
            or any(not 0<=i<len(actions) or actions[i][1] for i in indirect)):
        raise ValueError("Invalid action grid")

    @lru_cache(None)
    def attainable(index,ready,delay):
        if index==len(actions) and not ready:
            return delay,()
        trials=[]
        if index<len(actions):
            t,extra=actions[index]
            if index in indirect:
                # An intermediate waypoint is not a single safe leg.
                # Keep the full clock and wait for the current reply.
                t+=delay
            remaining,issued=attainable(index+1,ready+extra,max(0.,delay-t))
            trials.append((t+remaining,issued))
        for n in range(1,ready+1):
            if n not in widths:
                continue
            total,up=service(profile,n)
            if not 0<=up<=total:
                raise ValueError("Unbound service")
            remaining,issued=attainable(index,ready-n,total-up)
            trials.append((delay+up+remaining,((index,n),)+issued))
        return min(trials,default=(float("inf"),()),key=lambda v:(v[0],len(v[1]),v[1]))
    return attainable(0,0,0.)


def series(index,scene,start,order,price):
    steps=[]
    indirect=[]
    available=4
    for target in order:
        for kind,a,b,credit in (("move",start,target,0),("photo",target,target,1)):
            row=index.get((scene,kind,a,b))
            if not row:
                return None,None,None
            available=min(available,row["layouts"])
            if kind=="move" and row.get("indirect"):
                indirect.append(len(steps))
            steps.append((row[price],credit))
        start=target
    return tuple(steps),available,tuple(indirect)


def sweep(index,scene,initial,order,profile,price):
    actions,blocks,indirect=series(index,scene,initial,order,price)
    if not actions:
        return None
    efficient,dispatch=best(actions,profile,indirect=indirect)
    sequential,reads=best(actions,profile,widths=(1,),indirect=indirect)
    together=sum(t for t,_ in actions)+service(profile,len(order))[0]
    return dict(exact_s=efficient,singles_s=sequential,batch_s=together,
                serial_s=sum(t for t,_ in actions)+len(order)*service(profile,1)[0],
                issue=tuple(n for i,n in dispatch),layouts=blocks)


def barrier(index,profile,released,price="median_s"):
    """Only the two all-extrema warehouse tasks with a common S1..4 order.

    Release *after* paying for the mandatory primary sweep. Changes to
    the follow-up order use the released set only. No claim that any
    arbitrary traversal outside this action grammar has the same bound.
    """
    if (len(released)!=4 or not any(released) or any(type(x) is not bool for x in released)):
        raise ValueError("Not a complete extremum")
    scene="warehouse"
    duty=tuple("D"+str(i+1) for i,v in enumerate(released) if v)
    head=sweep(index,scene,"H",SITES,profile,price)
    if not head:
        raise ValueError("Missing survey timing")
    tails=[]
    for order in permutations(duty):
        follow=sweep(index,scene,"S4",order,profile,price)
        cost=index.get((scene,"move",order[-1],"H"))
        if not follow or not cost:
            raise ValueError("No matched tail movement")
        tails.append(dict(follow,return_s=cost[price],home_layouts=cost["layouts"],order=order))
    departure=6.+index[scene,"photo","H","H"][price]
    winners=min(tails,key=lambda v:v["exact_s"]+v["return_s"])
    optimal=departure+head["exact_s"]+winners["exact_s"]+winners["return_s"]
    common=departure+head["batch_s"]+tails[0]["exact_s"]+tails[0]["return_s"]
    phases=min(head["singles_s"],head["batch_s"])
    return dict(ideal_s=round(optimal,6),unchanged_route_s=round(common,6),
         first_group_loss_s=round(head["batch_s"]-head["exact_s"],6),
         first_single_loss_s=round(head["singles_s"]-head["exact_s"],6),
         hybrid_only_s=round(phases-head["exact_s"],6),
         post_release_s=round(common-optimal-(head["batch_s"]-head["exact_s"]),6),
         primary="-".join(map(str,head["issue"])),secondary="-".join(map(str,winners["issue"])),
         support=min([head["layouts"],index[scene,"photo","H","H"]["layouts"]]+
                     [min(t["layouts"],t["home_layouts"]) for t in tails]))
