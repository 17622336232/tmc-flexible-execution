"""V8 alternate fixed resource witness for a long, bounded mobile row.

The return tour is selected only after the last outer surface result is
available. All earlier movements are invariant to the unresolved bits.
"""
from itertools import product

from research.flexed_v8.proof import Load,Limits,Segment,certify


def hops(a,b):
    # This row has 2 m pitch and at most 1 m front-to-detail offset.
    # Observed intermediates must get >0.5 m closer. There can be one
    # closer S per remaining index-distance, including the target front.
    # Entering D from that front may require a separate directed leg.
    if a==b:
        return 0
    gap=abs(int(a[1:])-int(b[1:]))
    return max(1,gap+int(b.startswith("D")))


def overlaps(a,b):
    """Only an input already released before the pending read may move.

    All S fields are unconditional. On the inbound leg D can precede
    an adjacent previously released D, even if the approach has two legs.
    """
    return hops(a,b)==1 or (a.startswith("D") and b.startswith("D") and hops(a,b)==2)


def return_bound(a,b):
    """Maximum directed extra movement after a missing field.

    Charge the way back to the old pose and all legs needed to resume.
    Neither direction inherits a direct check from the other.
    """
    return hops(b,a)+hops(a,b)


def chain(route,opt,*,in_flight,age=0.,first_single=False):
    """One camera, one server, one moving body. Read every listed exposure.

    Only the first, directly admitted step or adjacent hops may overlap a
    reading. For longer uncommitted transfers, wait out this read. A failed
    exposure or unknown can be retried before any multi-hop commitment.
    """
    if not route:
        return 0.,0.,0
    move=opt["move_bound"]
    pic=opt["photo_bound"]
    ask=opt["service_bound"]
    check=opt["check_bound"]
    total=flight=0.
    sends=len(route)-int(in_flight)
    for i,a in enumerate(route):
        read=max(0.,ask-(age if i==0 else 0.))
        if i+1==len(route):
            total+=read+check
            break
        b=route[i+1]
        count=1 if first_single and i==0 else hops(a,b)
        physical=count*(move+check)+pic
        flight+=count*move
        total+=(max(read,physical) if count==1 or overlaps(a,b) else read+physical)+check
    return total,flight,sends


def dispatch_order(state,target):
    """Group all outstanding forward checks. Commit only an already released D."""
    todo=state.work()
    if (not state.order or not state.shutter or state.at not in todo or target==state.at
            or target not in todo or min(state.remaining,state.motion_left,state.sends)<0):
        return ()
    open_sites=tuple(k for k in todo if k.startswith("S") and k not in (state.at,target))
    return (state.at,target)+open_sites


def tail_order(state,revealed,done):
    """Only use already returned Boolean results at this boundary."""
    known={**state.facts,**revealed}
    unresolved=[]
    for k in state.order:
        if k not in known or type(known[k]) is not bool:
            raise ValueError("Premature release of a conditional phase")
        d="D"+k[1:]
        if known[k] and d not in state.facts and d not in done:
            unresolved.append(d)
    return tuple(sorted(unresolved,key=lambda k:int(k[1:]),reverse=True))


def completion_routes(position,debt,local):
    """Conservative alternatives for one complete-front record-only turn.

    A normal movement response follows the nominal continuation. The local
    permission applies only at this exact last front. In a reverse survey
    that local action may *change* the first D and thus the whole walk.
    """
    target="D"+position[1:]
    if not local or target not in debt:
        return ((debt,1),)
    if debt[0]==target:
        return ((debt,0),)
    return ((debt,0),((target,)+tuple(k for k in debt if k!=target),0))


def capacity(state,target,options):
    """Bound an explicit alternative that finishes the whole survey first.

    The first early transfer must have direct map admission before dispatch.
    Following long transfers allow a hop at each already surveyed intervening
    stop plus the local close-up leg. A reserved second attempt includes the reverse trip,
    one recovery exposure, one read and the return to the next checkpoint.
    """
    head=dispatch_order(state,target)
    if not head:
        return dict(ok=False,why="not-released")
    first=chain(head,options,in_flight=True,age=state.age,first_single=True)
    move=options["move_bound"]
    pic=options["photo_bound"]
    ask=options["service_bound"]
    home=options["home_bound"]
    check=options["check_bound"]
    position=head[-1]
    open_sites=tuple(k for k in head if k.startswith("S"))
    retry_steps=max(2,return_bound(state.at,target),
                    max((return_bound(a,b) for a,b in zip(head[1:],head[2:]) if overlaps(a,b)),default=0))
    branches={}
    tails=getattr(state,"collective_tails",())
    terminal=options.get("single_pass_camera") is True
    # An instrument with no detail stations has exactly one empty suffix.
    # A missing comparison result, an empty set of possibilities, or a
    # mixture of empty and nonempty detail paths does not establish this.
    if terminal and (tails!=((),) or state.local_detail or len(set(state.order))!=len(state.order)):
        return dict(ok=False,why="inconsistent-single-pass")
    if tails:
        # A single late result can change the status of many earlier sites.
        # This branch key exists only after the entire measurement phase.
        if (not target.startswith("S") or set(open_sites)!=(set(state.order)-set(state.facts))
                or any(k not in state.order or value is not False for k,value in state.facts.items())
                or (not terminal and any(not subset or set(subset)-set(state.order) for subset in tails))):
            return dict(ok=False,why="inconsistent-collective")
        keys=("comparison",)
        domains={"comparison":tuple(range(len(tails)))}
    else:
        keys=open_sites
        domains={k:(False,True) for k in keys}
    for bits in product(*(domains[k] for k in keys)):
        released=({k:k in tails[bits[0]] for k in state.order} if tails else dict(zip(open_sites,bits)))
        nominal=tail_order(state,released,head)
        choices=(completion_routes(position,nominal,state.local_detail)
                 if options.get("reserve_terminal_order") and position in open_sites else ((nominal,0),))
        bounds=[]
        for debt,record in choices:
            steps=hops(position,debt[0]) if debt else 0
            seconds,motion,sends=chain(debt,options,in_flight=False)
            retry_steps=max(retry_steps,max((return_bound(a,b) for a,b in zip(debt,debt[1:])
                                            if overlaps(a,b)),default=0))
            # Independent final confirmation even with a current grant.
            total=steps*(move+check)+(pic if debt else 0.)+seconds+home+(1+record)*(pic+ask+2*check)
            bounds.append((total,steps*move+motion+home,sends+1+record))
        branches[bits]=Load(*map(max,zip(*bounds)),exit="H")
    retry=Load(retry_steps*(move+check)+2*pic+ask+2*check,retry_steps*move,1,exit=position)
    # Recovery can be used at any single failure, including reacquisition
    # of the new viewpoint. Its cost commutes with the remaining serial
    # suffix, since this experiment has no intermediate release dates/TTL.
    def test(recovery):
        path=(Segment("one-recovery",(),{():recovery},entry=position,exit=position),
              Segment("released-details-and-home",keys,branches,entry=position,exit="H"))
        result=certify(path,domains,{k:first[0] for k in keys},
                  Limits(state.remaining,energy=state.motion_left,sends=state.sends,origin=position,destination="H"),
                  prefix=Load(*first,exit=position),depth=0)
        return path,result
    segments,bound=test(retry)
    extra={}
    if (options.get("recover_while_reading") and state.retry_window
            and (retry_steps==4 or state.retry_spent and retry_steps==2)
            and (not bound.admitted or bound.bound>=state.remaining)):
        from .read_rejoin import reserve
        alternative=reserve(state,head,options)
        if alternative and alternative.seconds<retry.seconds:
            alt_path,coverage=test(alternative)
            if coverage.admitted and coverage.bound<state.remaining:
                extra=dict(retry_during_read=True,retry_seconds=alternative.seconds,
                           previous_retry_s=retry.seconds,full_motion_legs=retry_steps,
                           omission_spent=state.retry_spent)
                segments,bound,retry=alt_path,coverage,alternative
    reason=bound.reason
    if bound.admitted and first[1]+retry.energy+max(v.energy for v in branches.values())>=state.motion_left:
        reason="reserve"
    elif bound.admitted and bound.bound>=state.remaining:
        reason="window"
    return dict(ok=bound.admitted and reason=="joint",why=reason,head=list(head),open=list(open_sites),
                retry_legs=retry_steps,extra_confirmation=True,
                branches=len(branches),steps=[q.name for q in segments],mode="inbound",**extra,
                seconds=first[0]+retry.seconds+max(v.seconds for v in branches.values()),
                sends=first[2]+retry.sends+max(v.sends for v in branches.values()),
                motion=first[1]+retry.energy+max(v.energy for v in branches.values()))
