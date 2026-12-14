"""Compare a *single* change to a released visit and an unsent survey.

Both alternatives start with the same unjudged frame at the same pose.
Reference: obey the requested visit, with or without a free joint answer
on that visit. Alternative: collect a second mandatory front before the
next query and keep the released visit on the return tour. Neither
alternative may observe the labels used to enumerate possible later tours.
"""
from math import isfinite
from statistics import median
from time import perf_counter

from .mobile import distance
from .pair_schedule import capacity as pair_capacity,frontier
from .recourse import capacity,paths,itinerary,evaluate,timing


def merged(route):
    """Replace two separate overlapping reads with *one* later service."""
    terms,motion,calls=route
    x,y=terms[:2]
    if any(role!=0 or not concurrent or tail for role,_,concurrent,tail in (x,y)):
        raise ValueError("No common front at which to resume")
    # The first travel interval can no longer overlap a request.
    # Once both sources exist, the next mandatory leg may overlap the pair.
    return ([(None,x[1],False,0.),(2,y[1],True,0.)]+terms[2:],motion,
            dict(calls,S=calls["S"]-1))


def quality(rows,minimum):
    if (len(rows)<minimum or len({r["case"] for r in rows})!=len(rows)
            or len({i for r in rows for i in r["sources"]})<minimum
            or any(len(r["sources"])!=2 or len(set(r["sources"]))!=2 or not r["ok"]
                   or not isfinite(r["duration"]) or r["duration"]<=0 for r in rows)):
        return False
    # A real target check is needed in addition to the binding-only online
    # checks. Never apply a run's own grade to predict its service.
    return sum(r.get("source_kind")!="returned-packet" for r in rows)>=minimum


def decide(s,goal,costs,opt,*,additional_error=0.):
    """Conservative development price for a combined intervention.

    The longest supported prior paired read competes with each recorded
    same-run pair of S,D median clocks, the current median and live history.
    Every possible future Boolean realization is compared on the *same*
    clocks. A loss on any realization affects the decision. A newly observed
    cost, intent, camera or mobility change requires another live check.
    """
    begin=perf_counter()
    limit=opt["compute_ms"]/1000.
    out=dict(at=s.at,goal=goal,selected="follow",why="scope")
    def finish(why):
        out.update(why=why,compute_s=perf_counter()-begin)
        if out["compute_s"]>limit:
            out.update(selected="follow",why="calculation-limit")
        return out
    f=frontier(s)
    if (not f or s.at!=f[0] or s.images!=3 or len(f)<3
            or min(s.remaining,s.sends,s.motion_left)<=0
            or any(not isfinite(v) for v in (s.remaining,s.sends,s.motion_left))
            or not 0<=additional_error<=1
            or any(distance(costs.goals[x],costs.goals[y])>opt["leg_span"] for x,y in zip(f[:2],f[1:3]))):
        return finish("scope")
    visit=capacity(s,goal,opt)
    if not visit["ok"]:
        return finish("visit-"+visit["why"])
    proof=pair_capacity(s,opt)
    out.update(single_proof=visit,proof=proof,target=f[1],next_site=f[2])
    if not proof["ok"]:
        return finish("pair-"+proof["why"])
    # Both recoveries must remain available. Use only the serial witness
    # here. It can repair both omitted surveys and one more result without
    # relying on any further pair being accepted by the controller.
    if not proof.get("recover_both"):
        return finish("future-packet-debt")
    prior=costs.prior
    rows=prior.get("adjacent_surveys",[])
    if not costs.shots or not quality(rows,opt["min_rows"]):
        return finish("no-quality-support")
    support=timing(costs,s.images,opt["min_rows"])
    if not support:
        return finish("no-service-support")
    normal=tuple(dict.fromkeys(support["blocks"]+[support["median"],support["local"]]))
    longest=max(r["duration"] for r in rows)
    shock=prior.get("entry_outage",0.)
    hazard=support["timeout"]
    if (not 0<=shock<1 or any(not all(isfinite(t) and t>0 for t in clock) for clock in normal)
            or any(not 0<=p<1 for p in hazard.values())):
        return finish("bad-support")
    shot=median(costs.shots)
    gain=single_gain=float("inf")
    risk=single_risk=-1.
    raw=float("inf")
    cases=0
    # Charge a common episode interruption and exposure by role. A paired
    # survey occupies one S slot. Include the possibility of additional
    # semantic loss on the new prompt in sensitivity tests. No credit for
    # confirmed real-world accuracy beyond the historical support.
    def delivery(calls):
        return (1.-shock)*((1.-hazard["S"])**calls["S"])*((1.-hazard["D"])**calls["D"])
    for branch in paths(s):
        if perf_counter()-begin>limit:
            return finish("calculation-limit")
        ordinary=itinerary(s,goal,costs,opt,branch,"later",shot)
        later=merged(ordinary)
        follow=[itinerary(s,goal,costs,opt,branch,k,shot) for k in ("joint","separate")]
        if any(t[1]>=s.motion_left or sum(t[2].values())>s.sends for t in [later,ordinary]+follow):
            return finish("unpriced-reference")
        pc=delivery(later[2])*(1.-additional_error)
        ps=delivery(ordinary[2])
        for ref in follow:
            pr=delivery(ref[2])
            risk=max(risk,pr-pc)
            single_risk=max(single_risk,pr-ps)
            for clock in normal:
                a=evaluate(later,clock+(longest,))[0]
                b=evaluate(ref,clock)[0]
                solo=evaluate(ordinary,clock)[0]
                if max(a,b,solo)+limit>=s.remaining:
                    return finish("unpriced-time")
                # Keep both deadlines even if the plans have different sends.
                saving=pr*(b-s.remaining)-pc*(a-s.remaining)-limit
                single_gain=min(single_gain,pr*(b-s.remaining)-ps*(solo-s.remaining)-limit)
                raw=min(raw,b-a)
                gain=min(gain,saving)
                cases+=1
    if not cases:
        return finish("empty")
    out.update(gain_s=gain,risk_delta=risk,raw_floor_s=raw,
               single_gain_s=single_gain,single_risk_delta=single_risk,
               cases=cases,paired_upper_s=longest,role_clocks=len(normal),
               paired_rows=len(rows),outage=shock,hazards=hazard,
               extra_error=additional_error,
               assumption="Role-matched risks and common outages. Historical quality is not a guarantee.")
    if single_gain>opt["margin"] and single_risk<=0. and (risk>0. or single_gain>=gain):
        out.update(selected="single-later")
        return finish("unbundled-return")
    if gain>opt["margin"] and risk<=0.:
        out.update(selected="pair-later")
        return finish("whole-return")
    return finish("preserve")
