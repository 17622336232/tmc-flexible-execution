"""V8 alternate fixed resource witness for a long, bounded mobile row.

The return tour is selected only after the last outer surface result is
available. All earlier movements are invariant to the unresolved bits.
"""
from itertools import product

from research.flexed_v8.proof import Load,Limits,Segment,certify


def hops(a,b):
    # One service stop per physical bay. Do not conflate declared whole
    # positions with the order in which the controller discovered them.
    return 0 if a==b else max(1,abs(int(a[1:])-int(b[1:])))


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
        total+=(max(read,physical) if count==1 else read+physical)+check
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


def capacity(state,target,options):
    """Bound an explicit alternative that finishes the whole survey first.

    The first early transfer must have direct map admission before dispatch.
    Following long transfers allow a hop at each already surveyed intervening
    stop. A reserved second attempt includes at most one outward step to undo,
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
    branches={}
    for bits in product((False,True),repeat=len(open_sites)):
        released=dict(zip(open_sites,bits))
        debt=tail_order(state,released,head)
        steps=hops(position,debt[0]) if debt else 0
        seconds,motion,sends=chain(debt,options,in_flight=False)
        # A real standing instruction can authorize an evidence-only
        # hand-in at H. Otherwise retain a camera exposure and a final ask.
        delivery=0. if state.verified_finish else pic+ask
        total=steps*(move+check)+(pic if debt else 0.)+seconds+home+delivery+2*check
        branches[bits]=Load(total,steps*move+motion+home,sends+int(not state.verified_finish),exit="H")
    retry=Load(2*move+2*pic+ask+4*check,2*move,1,exit=position)
    # Recovery can be used at any single failure, including reacquisition
    # of the new viewpoint. Its cost commutes with the remaining serial
    # suffix, since this experiment has no intermediate release dates/TTL.
    segments=(Segment("one-recovery",(),{():retry},entry=position,exit=position),
              Segment("released-details-and-home",open_sites,branches,entry=position,exit="H"))
    bound=certify(segments,{k:(False,True) for k in open_sites},{k:first[0] for k in open_sites},
                  Limits(state.remaining,energy=state.motion_left,sends=state.sends,origin=position,destination="H"),
                  prefix=Load(*first,exit=position),depth=0)
    return dict(ok=bound.admitted,why=bound.reason,head=list(head),open=list(open_sites),
                branches=len(branches),steps=[q.name for q in segments],mode="inbound",
                seconds=first[0]+retry.seconds+max(v.seconds for v in branches.values()),
                sends=first[2]+retry.sends+max(v.sends for v in branches.values()),
                motion=first[1]+retry.energy+max(v.energy for v in branches.values()))
