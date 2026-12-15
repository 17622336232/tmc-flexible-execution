"""Reserve a second, independently permitted packet as a missing-field fallback.

Only mandatory outer surfaces can share a request. No co-read of a close-up,
no transfer of one field's authority, no claim that two outputs will arrive.
"""
from itertools import combinations,product
from time import perf_counter

from research.flexed_v8.inbound import hops,completion_routes
from research.flexed_v8.mobile import detail


def packets(forward):
    return tuple(tuple(forward[i:i+2]) for i in range(0,len(forward),2))


def revisits(order,known,unknown):
    """Only real available results decide which location to visit next."""
    for s in sorted(order,key=lambda k:int(k[1:]),reverse=True):
        if s in unknown or type(known.get(s)) is not bool:
            return s
        if known[s] and detail(s) not in known:
            return detail(s)
    return "H"


def prefix(groups,opt,sent,age):
    """Finish the remaining mandatory survey. Revisit no missing field yet."""
    move=opt["move_bound"]
    leg=move+opt["photo_bound"]+opt["check_bound"]
    check=opt["check_bound"]
    seconds=travel=0.
    for j,packet in enumerate(groups):
        if len(packet)==2 and not (sent and j==0):
            seconds+=leg
            travel+=move
        wait=max(0.,opt["service_bound"]-(age if sent and j==0 else 0.))
        next_stop=j+1<len(groups)
        # During this read, only move to the next mandatory, nominated bay.
        if next_stop:
            travel+=move
        seconds+=max(wait,leg if next_stop else 0.)+check
    return seconds,travel,len(groups)-int(sent)


def reverse_time(where,tour,opt,*,spares=0):
    """Already known visits overlap only after a D read on an adjacent leg.

    A missing S stays stationary while it is being read. In particular, this
    never anticipates the branch deciding whether its own D is allowed.
    """
    m,p,a,c=(opt[k+"_bound"] for k in ("move","photo","service","check"))
    duration=travel=0.
    for i,site in enumerate(tour):
        before=where if i==0 else tour[i-1]
        legs=hops(before,site)
        travel+=legs*m
        step=legs*(m+c)+p
        if i and legs<=2 and before.startswith("D") and abs(int(site[1:])-int(before[1:]))<=1:
            # One fresh, separately timestamped spare per remaining allowed
            # omission can be taken before departure. It has no semantic
            # value until shown. It cannot replace an explicit reinspection.
            duration+=max(0.,spares*(p+c)+step-a)
        else:
            duration+=step
        duration+=a+c
    return duration,travel,len(tour)


def load(s,opt,forward,sent,bits,missing,unanswered=(),*,buffered=False,separate=False):
    """Price one branch of a fixed non-clairvoyant policy, not a per-label optimum."""
    groups=tuple((k,) for k in forward) if separate else packets(forward)
    seconds,travel,calls=prefix(groups,opt,sent,s.age)
    known={**s.facts,**dict(zip(unanswered+forward,bits))}
    sequence=[]
    for site in sorted(s.order,key=lambda k:int(k[1:]),reverse=True):
        if site in missing:
            sequence.append(site)
        if known[site] is True and detail(site) not in known:
            sequence.append(detail(site))
    extra=3-len(missing)
    t,r,n=reverse_time(forward[-1],sequence,opt,spares=extra if buffered else 0)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    # No credit for an unasked image. Each omission reserves an independent
    # request. An unused held exposure cannot authorize H or a new D.
    repair=p+a+2*c if buffered else 2*(m+c)+p+c+max(a,2*(m+c)+p)
    record=0
    if opt.get("reserve_terminal_order") and not missing:
        choices=completion_routes(forward[-1],tuple(sequence),s.local_detail)
        record=choices[0][1]
        if len(choices)>1:
            other=reverse_time(forward[-1],choices[1][0],opt,spares=extra if buffered else 0)
            t,r=max(t,other[0]),max(r,other[1])
    return (seconds+t+extra*repair+h+(1+record)*(p+a+2*c),
            travel+r+(0 if buffered else 4*extra*m)+h,calls+n+extra+1+record)


def compile_load(s,opt,forward,sent,unanswered,buffered,commits):
    """Local table for this call only, without reusing any branch outcome.

    A reverse movement's cost depends on endpoints, the first-leg flag
    and the number of remaining spare shots. Every assignment still pays
    for its own visits, order, service times, recovery and return.
    """
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    seconds,travel,calls=prefix(commits,opt,sent,s.age)
    repair=p+a+2*c if buffered else 2*(m+c)+p+c+max(a,2*(m+c)+p)
    order=tuple((k,detail(k)) for k in sorted(s.order,key=lambda k:int(k[1:]),reverse=True))
    ready=unanswered+forward
    table={}
    def evaluate(bits):
        known={**s.facts,**dict(zip(ready,bits))}
        walk=[(site,d if known[site] is True and d not in known else None) for site,d in order]
        def price(missing):
            more=3-len(missing)
            spares=more if buffered else 0
            at=forward[-1]
            t=f=0.
            n=0
            for site,visit in walk:
                for goal in (site if site in missing else None,visit):
                    if goal is None:
                        continue
                    key=at,goal,n==0,spares
                    if key not in table:
                        legs=hops(at,goal)
                        step=legs*(m+c)+p
                        if n and legs<=2 and at.startswith("D") and abs(int(at[1:])-int(goal[1:]))<=1:
                            step=max(0.,spares*(p+c)+step-a)
                        table[key]=step,legs*m
                    step,motion=table[key]
                    t+=step
                    t+=a+c
                    f+=motion
                    n+=1
                    at=goal
            record=0
            if opt.get("reserve_terminal_order") and not missing:
                visits=tuple(d for _,d in walk if d is not None)
                choices=completion_routes(forward[-1],visits,s.local_detail)
                record=choices[0][1]
                if len(choices)>1:
                    other=reverse_time(forward[-1],choices[1][0],opt,spares=spares)
                    t,f=max(t,other[0]),max(f,other[1])
            return (seconds+t+more*repair+h+(1+record)*(p+a+2*c),
                    travel+f+(0 if buffered else 4*more*m)+h,calls+n+more+1+record)
        return price
    return evaluate


def reserve(s,opt,*,sent=False,unanswered=(),committed=False,separate=False):
    """Finite alternative under the same missing-field, return and request cap."""
    started=perf_counter()
    pending=tuple(k for k in s.order if k not in s.facts)
    # A previous packet may have produced only a partial answer. Keep its
    # unresolved fields as actual debt, never as surveyed, negative or free.
    forward=pending[len(unanswered):]
    if (not s.shutter or (separate and (not committed or sent)) or
            len(forward)<(2 if unanswered or committed else 4) or len(pending)>6
            or len(unanswered)>3 or tuple(unanswered)!=pending[:len(unanswered)]
            or len(s.order)!=len(set(s.order)) or s.at!=forward[int(sent)]
            or any(not k.startswith("S") or not k[1:].isdigit() for k in s.order)
            or any(type(s.facts[k]) is not bool for k in s.order if k in s.facts)
            or any(detail(k) in s.facts and s.facts.get(k) is not True for k in s.order)
            or any(abs(int(x[1:])-int(y[1:]))!=1 for x,y in zip(forward,forward[1:]))):
        return dict(ok=False,why="no-second-pair")
    commits=tuple((k,) for k in forward) if separate else packets(forward)
    owed=sum(v.startswith("D") for v in s.work())
    # No complete normal survey with an earlier unresolved front. Otherwise
    # a positive last bay with a local continuation needs no extra command.
    # A negative one displaces a possible D read rather than adding a slot.
    extra_turn=int(bool(opt.get("reserve_terminal_order")) and not unanswered and not s.local_detail)
    needed=len(commits)-int(sent)+len(pending)+owed+3+1+extra_turn
    if needed>s.sends:
        return dict(ok=False,why="requests",sends=needed)
    count=0
    seconds=travel=calls=0.
    # In this static row a later, distinct photo of the same released
    # detail is admissible even when the vehicle has moved away. Keep a
    # cheaper no-spare recovery wherever the full reverse route fits.
    buffered=bool(opt.get("retained_sources",True))
    unbuffered=[0.,0.]
    # Use all joint assignments. Missing means no value may be used until
    # the new survey result, even when that latent value would be negative.
    unavailable=[unanswered+x for n in range(4-len(unanswered)) for x in combinations(forward,n)]
    # All positives is a legal branch, not an assertion about this row.
    # One infeasible branch suffices to reject a fixed witness. Admission
    # still requires every assignment and every missing-field subset.
    price=compile_load(s,opt,forward,sent,unanswered,buffered,commits)
    m,p,a,c=(opt[k+"_bound"] for k in ("move","photo","service","check"))
    diff=2*(m+c)+p+c+max(a,2*(m+c)+p)-(p+a+2*c)
    for bits in product((True,False),repeat=len(pending)):
        if perf_counter()-started>opt["compute_ms"]/1000:
            return dict(ok=False,why="calculation-limit")
        charge=price(bits)
        for missing in unavailable:
            t,f,n=charge(missing)
            if buffered:
                more=3-len(missing)
                # All extra frames are paid in t. Ignoring that possible
                # free space yields an upper bound on the return policy.
                unbuffered[0]=max(unbuffered[0],t+more*diff)
                unbuffered[1]=max(unbuffered[1],f+more*4*m)
            seconds=max(seconds,t)
            travel=max(travel,f)
            calls=max(calls,n)
            count+=1
            if t>=s.remaining or f>=s.motion_left:
                return dict(ok=False,why="time" if t>=s.remaining else "motion",
                            first_violation=dict(seconds=t,motion=f,sends=n,
                                                 positive_count=sum(bits),missing_count=len(missing)),
                            cases=count,sends=needed)
    if calls!=needed:
        raise ValueError("Inconsistent worst-case slot budget")
    if buffered and unbuffered[0]<s.remaining and unbuffered[1]<s.motion_left:
        seconds,travel=unbuffered
        buffered=False
    why=("motion" if travel>=s.motion_left else "time" if seconds>=s.remaining else "covered")
    return dict(ok=why=="covered",why=why,seconds=seconds,motion=travel,sends=calls,
                mode="survey-fallback",cases=count,packets=[list(v) for v in commits],
                recover_fields=3,extra_confirmation=True,unanswered=list(unanswered),
                protect_before_departure=buffered,plain_return=unbuffered if buffered else None,
                committed=committed,separate=separate)
def protection(s,opt,remaining):
    """Price a reversible return versus held evidence on this exact D read.

    Only already released D positions or a still mandatory S can be next.
    Retained exposures are allowed solely for omission, in a static epoch.
    A request to reinspect or a change of plan always goes back to GPT.
    """
    if (not s.shutter or not s.at.startswith("D") or remaining not in (1,2,3)
            or revisits(s.order,s.facts,())!=s.at or s.facts.get("S"+s.at[1:]) is not True):
        return dict(mode="ordinary")
    next_site=revisits(s.order,{**s.facts,s.at:"read-pending"},())
    if next_site=="H" or abs(int(s.at[1:])-int(next_site[1:]))>1:
        return dict(mode="ordinary")
    unknown=tuple(k for k in s.order if k not in s.facts)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    loads=[]
    for bits in product((False,True),repeat=len(unknown)):
        known={**s.facts,**dict(zip(unknown,bits))}
        queue=[]
        for k in sorted(s.order,key=lambda k:int(k[1:]),reverse=True):
            if k in unknown:
                queue.append(k)
            if known[k] is True and detail(k) not in s.facts:
                queue.append(detail(k))
        if queue[:2]!=[s.at,next_site]:
            return dict(mode="ordinary")
        # Ignore age for this bound. The running request has already paid
        # its shutter and its reservation. H may still require a question.
        t,r,n=reverse_time(s.at,queue,opt,spares=remaining)
        loads.append((t-p+h+p+a+2*c+remaining*(p+a+2*c),r+h,n+remaining))
    t,r,n=map(max,zip(*loads))
    delta=2*(m+c)+p+c+max(a,2*(m+c)+p)-(p+a+2*c)
    old=[t+remaining*delta,r+4*remaining*m,n]
    def fits(seconds,motion,requests):
        return seconds<s.remaining and motion<s.motion_left and requests<=s.sends
    mode="ordinary" if fits(*old) else "retain" if fits(t,r,n) else "wait"
    return dict(mode=mode,target=next_site,remaining=remaining,seconds=t,motion=r,sends=n,
                plain_return=old,branches=len(loads))
