"""Revalidate a previously offered conditional action at the actual receipt boundary."""
from .evidence import HEADINGS
from .experience import Sample,Price,choose,continuation_history,entry_stress
from .proof import Load,Segment,Limits,certify
from statistics import median

def propose(ledger,reply,view,prior_offers,just_returned):
    if (not ledger or ledger.unbound or ledger.conflict or not view or
            (reply.get("action") or {}).get("type")!="record" or reply.get("report")):
        return None
    remaining=ledger.contract.remaining(ledger.facts)
    if not remaining or not all(q in prior_offers for q in remaining):
        return None
    if len({q.view for q in remaining})!=1 or remaining[0].view==view:
        return None
    for q in remaining:
        if (not q.gate or q.gate[0] not in just_returned or
                not all(q.permits(stage,ledger.facts) for stage in ("move","photo","read"))):
            return None
        if any(p.view==q.view for p in ledger.photos.values()):
            return None
    if any(q.view==view and q.name not in ledger.facts and q.permits("read",ledger.facts)
           for q in ledger.contract.work):
        return None
    return dict(view=remaining[0].view,open=sorted(q.name for q in remaining),
                gates=sorted([list(q.gate) for q in remaining]))


def price_offer(proposal,view,finish,state,opts,history):
    """Only a confirmed, previously offered single destination can skip an idle turn.

    An admissible suffix covers a fresh image, terminal reading, and one
    additional camera/recheck. At both arrivals the original controller can
    resume. Known action/service failures stay in the stress groups.
    """
    target=proposal["view"]
    if (target!=finish or target==view or view not in HEADINGS or target not in HEADINGS
            or len(proposal["open"])!=1):
        return dict(selected="wait",why="unverified-future")
    steps=abs(HEADINGS[target]-HEADINGS[view])
    duration=opts["turn_limit"]*steps+opts["check_limit"]
    check=opts["shutter_limit"]+opts["service_limit"]+opts["check_limit"]
    continuation=Segment("read-and-verify",("initial",),{("known",):Load(check,sends=1,exit=target),
        ("missing",):Load(check*2,sends=2,exit=target)},entry=target,exit=target)
    proof=certify((continuation,),{"initial":("known","missing")},{"initial":0},
                  Limits(state["remaining"],sends=state["sends"],origin=target,destination=target),
                  prefix=Load(duration,exit=target))
    if not proof.admitted:
        return dict(selected="wait",why=proof.reason)
    history=continuation_history(history,state,opts)
    if not history.get("medium") or any(not x["ok"] for x in history["medium"]):
        return dict(selected="wait",why="unsolved-continuation-uncertainty")
    chain=history.get("release",[])
    if len(chain)<2 or any(not s["matched"] for s in chain):
        return dict(selected="wait",why="insufficient-continuation-support")
    rows=[Sample("turn%d"%i,r["method"],r["seconds"],("repeat",)) for i,r in enumerate(chain)]
    normal=median([s["duration"] for s in history["medium"] if s["ok"]])
    # Transfer is conditional on the same operation and effort. The extra
    # request may be half the shortest observed, recovery may require another
    # call, or a service failure can affect both paths identically.
    groups={"repeat":rows,"short": [Sample("short","stress",min(s.duration for s in rows)*.5,("repeat",))],
            "revisit":[Sample("replan","stress",normal,("replan",),weight=.15),
                       Sample("usual","stress",min(s.duration for s in rows),("repeat",),weight=.70),
                       Sample("failure","stress",normal,("failed",),weight=.15)]}
    move=history["motions"].get(view+target) or [history["archival_motion"]["successes"]["median"]*steps]
    common=median(move)+median(history["captures"])+normal+opts["parse_price"]
    def price(k,row):
        if row.outcome==("failed",):
            return Price(state["remaining"],state["remaining"],1.,1.)
        extra=(row.duration if k=="wait" else 0.) if row.outcome==("repeat",) else (
               0. if k=="wait" else normal+median(move))
        cost=common+extra
        fail=float(cost>state["remaining"])
        total=min(cost,state["remaining"])
        return entry_stress(Price(total,total,fail,fail),history,state["remaining"])
    result=choose("wait",["release"],groups,price,margin=opts["margin"],max_risk=opts["risk"],
                  overhead=opts["compute_ms"]/1000)
    return {**result,"proof_bound_s":proof.bound,"proof":proof.leaves,
            "prior_samples":len(chain),"assumption":"same post-gate move, one bounded camera retry"}
