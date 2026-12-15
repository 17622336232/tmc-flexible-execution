"""Shared comparisons over all returned observations.

This module does not produce a work order, assign physical permissions or
read the world. It enumerates possible final release sets for the two
order statistics and uses the existing V8 cost and joint-budget checks.
"""
from itertools import combinations
from math import isfinite
from statistics import median

from .experience import Sample,Price,survival,windows,choose


def possibilities(sites,measurements,op):
    """Exact over nonnegative integer observations with ties and no known upper bound.

    The best known observations either survive as a group or all lose to a
    new extreme. Previously observed nonleaders can no longer be selected.
    Never call these speculative sets permissions.
    """
    if (op not in ("all_min","all_max") or not 1<=len(sites)<=6 or len(set(sites))!=len(sites)
            or any(type(measurements[k]) is not int or measurements[k]<0
                   for k in sites if k in measurements)):
        raise ValueError("Invalid comparison scope or measurement")
    unseen=[k for k in sites if k not in measurements]
    known={k:measurements[k] for k in sites if k in measurements}
    value=(min if op=="all_min" else max)(known.values()) if known else None
    leaders={k for k,v in known.items() if v==value}
    results=[]
    for size in range(len(unseen)+1):
        for tie in combinations(unseen,size):
            if leaders and (op=="all_min" or value>0 or size==len(unseen)):
                results.append(tuple(k for k in sites if k in leaders or k in tie))
            if tie and (not leaders or op=="all_max" or value>0):
                results.append(tuple(tie))
    return tuple(results)


def verified_suffix(order,selected,loss,opt,local):
    """The last missing survey must return *before* every conditional leg.

    The ordinary reverse walk can touch an earlier detail before recovering
    a missing survey. For a global comparison, repair the survey first.
    """
    from .survey_reserve import reverse_time
    visits=([loss] if loss else [])+["D"+k[1:] for k in reversed(order) if k in selected]
    seconds,motion,n=reverse_time(order[-1],visits,opt,spares=3)
    p,a,c=(opt[k+"_bound"] for k in ("photo","service","check"))
    if opt.get("reserve_terminal_order") and loss is None and not (local and order[-1] in selected):
        seconds+=p+a+2*c
        n+=1
    remaining=3-int(loss is not None)
    return seconds+remaining*(a+c),motion,n+remaining


def choose_pending(s,target,costs,opt,proof):
    """Compare two orders with an identical, fully reserved suffix.

    At a global barrier the next independent survey is required in every
    branch. The same eventual list of conditional visits, including ties,
    follows either ordering. Only a successful live reply can save time.
    Match request role and attachment count, never a local trigger rate.
    """
    from .inbound import hops
    no=dict(selected="wait",why="no-collective-support",scores={})
    if (not s.collective_tails or not proof.get("ok") or not s.at.startswith("S")
            or not target.startswith("S") or hops(s.at,target)!=1 or not costs.shots
            or s.age<0 or s.age>=opt["service_bound"]):
        return no
    rows=[]
    # A commissioned one-image response is a different service role.
    # Never borrow normal multi-image decision samples for its price.
    if opt.get("commissioned"):
        from .decision_clocks import camera_samples
        if s.images!=1:
            return no
        observed=camera_samples(costs.prior,opt)
    else:
        observed=costs.prior.get("mobile",())
    for i,v in enumerate(observed):
        if v["role"]!="S" or v["n"]!=s.images:
            continue
        if (v["status"] not in ("complete","timeout","network_error")
                or not isfinite(v["duration"]) or v["duration"]<=0):
            return no
        rows.append(Sample(str(i),v["block"].split("/")[0],v["duration"],(),status=v["status"]))
    alive,uncertain=survival(rows,s.age)
    minimum=max(4,opt["min_rows"])
    if uncertain or len({v.block for v in alive if v.status=="complete"})<minimum:
        return no
    groups=windows(alive,n=opt["resamples"],minimum=minimum)
    # The whole service channel can change speed within a run. Only an
    # already accepted receipt can change the *next* residual-time estimate.
    previous=[v for key,v in costs.feedback if key.startswith("S") and isfinite(v) and v>0]
    if previous:
        center=median(r.duration for r in rows if r.status=="complete")
        ratio=(3*center+sum(previous))/((3+len(previous))*center)
        shifted=[Sample(r.key+"-updated",r.block,r.duration*ratio,(),status=r.status)
                 if r.status=="complete" else r for r in rows]
        live,_=survival(shifted,s.age)
        if len(live)>=minimum:
            groups["earlier-receipts"]=live
    motion=costs.front_duration(s.at,target,minimum)
    photo=median(costs.shots)
    if (not 0<motion<=opt["move_bound"] or not 0<photo<=opt["photo_bound"]):
        return no
    # The prefix paid by inbound.chain begins with max(remaining ask,
    # next transfer plus shutter). The check after it is still in 'tail'.
    tail=proof["seconds"]-max(opt["service_bound"]-s.age,
                               opt["move_bound"]+opt["check_bound"]+opt["photo_bound"])
    if tail<0:
        return no
    # A named search can stop on this very receipt. Reserve all remaining
    # visits above, but never count a future camera as certainly useful.
    hit=0.
    if opt.get("single_target"):
        if (not s.verified_finish or s.collective_tails!=((),) or not opt.get("single_pass_camera")
                or len(s.work())<2 or s.at!=s.work()[0]):
            return no
        home,away=costs.travel(s.at,"H"),costs.travel(target,"H")
        if not (0<home<=opt["home_bound"] and 0<away<=opt["home_bound"]):
            return no
        hit=1./len(s.work())
    def cost(mode,r,p):
        if r.status!="complete" or r.duration>opt["service_bound"]:
            return Price(s.remaining,s.remaining,1,1)
        wait=r.duration-s.age
        duration=tail+(wait+motion+photo if mode=="wait" else max(wait,motion+photo))
        if p:
            # Same measured pending service and unchanged continuation on
            # a miss. On a hit pay the full non-cancellable movement and
            # return from the new pose, including an unused photograph.
            done=wait+home if mode=="wait" else max(wait,motion+photo)+away
            if max(done,duration)>=s.remaining:
                return Price.unknown(s.remaining)
            duration=p*done+(1.-p)*duration
        if duration>=s.remaining:
            return Price.unknown(s.remaining)
        return Price(duration,duration)
    # A randomized layout does not imply random order after GPT has seen
    # the initial image. Conditional on each clock history, the paired
    # saving is affine in the probability of finding the target here. With
    # no calibrated selection data the two endpoints suffice. Permit the
    # direction to depend on the *current* pose but never on the answer.
    def evaluate(p):
        return choose("wait",["advance-survey"],groups,lambda mode,r:cost(mode,r,p),margin=opt["margin"],
                      max_risk=0.,overhead=opt["compute_ms"]/1000)
    decision=evaluate(hit)
    if hit and opt.get("unknown_position"):
        edges={}
        for p,key in ((0.,"miss"),(1.,"hit")):
            candidate=evaluate(p)
            edges[key]=candidate["scores"].get("advance-survey",{})
        admissible=all(r.get("accepted") is True for r in edges.values())
        binding=min(edges,key=lambda k:edges[k].get("gain_s",float("-inf")))
        decision.update(blind_comparison=decision["scores"],endpoint_scores=edges,
                        binding_outcome=binding,scores={"advance-survey":edges[binding]},
                        selected="advance-survey" if admissible else "wait",
                        why="both-outcomes" if admissible else "uncertain-target-position")
    decision.update(measured_context=len(alive),matched_failures=sum(r.status!="complete" for r in alive),
                    comparison_branches=len(s.collective_tails),next_approach_s=motion,shutter_s=photo,
                    prior_trigger_rate_used=False)
    if hit:
        decision.update(home_here_s=home,home_after_s=away)
        if opt.get("unknown_position"):
            decision.update(position_interval=[0.,1.],blind_reference_mass=hit,
                            hit_rule="unidentified position after selecting a visit")
        else:
            decision.update(conditional_hit_mass=hit,
                            hit_rule="one public ID, random placement among unseen sites")
    return decision
