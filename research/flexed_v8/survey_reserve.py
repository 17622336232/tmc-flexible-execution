"""Reserve a second, independently permitted packet as a missing-field fallback.

Only mandatory outer surfaces can share a request. No co-read of a close-up,
no transfer of one field's authority, no claim that two outputs will arrive.
"""
from itertools import combinations,product
from time import perf_counter

from research.flexed_v8.inbound import hops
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


def reverse_time(where,tour,opt):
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
        if i and legs==1 and before.startswith("D"):
            duration+=max(0.,step-a)
        else:
            duration+=step
        duration+=a+c
    return duration,travel,len(tour)


def load(s,opt,forward,sent,bits,missing,unanswered=()):
    """Price one branch of a fixed non-clairvoyant policy, not a per-label optimum."""
    groups=packets(forward)
    seconds,travel,calls=prefix(groups,opt,sent,s.age)
    known={**s.facts,**dict(zip(unanswered+forward,bits))}
    sequence=[]
    for site in sorted(s.order,key=lambda k:int(k[1:]),reverse=True):
        if site in missing:
            sequence.append(site)
        if known[site] is True and detail(site) not in known:
            sequence.append(detail(site))
    t,r,n=reverse_time(forward[-1],sequence,opt)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    # Three missing facts at any locations. If a D read misses after
    # advancing one step, return once, reshoot and read. While it is read,
    # that same one step back can again be overlapped. Pay both movements.
    extra=3-len(missing)
    repair=m+p+2*c+max(a,m+p+c)
    return (seconds+t+extra*repair+h+p+a+2*c,
            travel+r+2*extra*m+h,calls+n+extra+1)


def reserve(s,opt,*,sent=False,unanswered=()):
    """Finite alternative under the same missing-field, return and request cap."""
    started=perf_counter()
    pending=tuple(k for k in s.order if k not in s.facts)
    # A previous packet may have produced only a partial answer. Keep its
    # unresolved fields as actual debt, never as surveyed, negative or free.
    forward=pending[len(unanswered):]
    if (not s.shutter or len(forward)<(2 if unanswered else 4) or len(pending)>6
            or len(unanswered)>3 or tuple(unanswered)!=pending[:len(unanswered)]
            or len(s.order)!=len(set(s.order)) or s.at!=forward[int(sent)]
            or any(not k.startswith("S") or not k[1:].isdigit() for k in s.order)
            or any(type(s.facts[k]) is not bool for k in s.order if k in s.facts)
            or any(detail(k) in s.facts and s.facts.get(k) is not True for k in s.order)
            or any(abs(int(x[1:])-int(y[1:]))!=1 for x,y in zip(forward,forward[1:]))):
        return dict(ok=False,why="no-second-pair")
    commits=packets(forward)
    owed=sum(v.startswith("D") for v in s.work())
    needed=len(commits)-int(sent)+len(pending)+owed+3+1
    if needed>s.sends:
        return dict(ok=False,why="requests",sends=needed)
    count=0
    seconds=travel=calls=0.
    # Use all joint assignments. Missing means no value may be used until
    # the new survey result, even when that latent value would be negative.
    unavailable=[unanswered+x for n in range(4-len(unanswered)) for x in combinations(forward,n)]
    for bits in product((False,True),repeat=len(pending)):
        if perf_counter()-started>opt["compute_ms"]/1000:
            return dict(ok=False,why="calculation-limit")
        for missing in unavailable:
            t,f,n=load(s,opt,forward,sent,bits,missing,unanswered)
            seconds=max(seconds,t)
            travel=max(travel,f)
            calls=max(calls,n)
            count+=1
    if calls!=needed:
        raise ValueError("Inconsistent worst-case slot budget")
    why=("motion" if travel>s.motion_left else "time" if seconds>s.remaining else "covered")
    return dict(ok=why=="covered",why=why,seconds=seconds,motion=travel,sends=calls,
                mode="survey-fallback",cases=count,packets=[list(v) for v in commits],
                recover_fields=3,extra_confirmation=True,unanswered=list(unanswered))
