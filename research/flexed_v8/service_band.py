"""Conditional service cost on approved, same-role single readings.

All cameras, grants and reservations are independent of this estimate.
No assumptions of motion in the reference plan are weakened.
"""
from collections import defaultdict
from math import isfinite


def envelope(history,opt):
    """Keep failures in the risk count, never use them as fast answers.

    Within each attachment count, one earlier layout receives one vote.
    Replace one layout mean with either extreme observed service. This is
    a sensitivity range for the *mean*, not a confidence interval or a
    prediction of the duration of the next call. Take the union for both
    possible widths. An unknown response shape or missing evidence disables
    this estimate. Keep the legacy time and reservation calculations intact.
    """
    by_width={k:defaultdict(list) for k in (3,4)}
    observed=[]
    stops=defaultdict(list)
    for row in history.get("mobile",()):
        block=row["block"]
        if row["role"]!="D" or block.endswith("/original"):
            continue
        group=block.split("/")[0]
        width=row["n"]
        d=row["duration"]
        if (not group or type(width) is not int or width not in by_width
                or type(d) not in (int,float) or not isfinite(d) or d<=0):
            return None
        abort=row["status"] in ("timeout","network_error")
        stops[group].append(int(abort))
        if abort:
            continue
        if row["status"]!="complete" or row.get("outcome") is not True or d>opt["service_bound"]:
            return None
        by_width[width][group].append(d)
        observed.append(d)
    if any(len(g)<max(2,opt["min_rows"]) for g in by_width.values()):
        return None
    a,b=min(observed),max(observed)
    shapes={}
    for width,groups in by_width.items():
        means=[sum(c)/len(c) for c in groups.values()]
        n=len(means)
        shapes[str(width)]=dict(groups=n,completed=sum(map(len,groups.values())),
            low=max(a,(sum(means)-max(means)+a)/n),high=min(b,(sum(means)-min(means)+b)/n))
    rates=[sum(group)/len(group) for group in stops.values()]
    worst=max(sum(rates)/len(rates),(sum(rates)-min(rates))/(len(rates)-1))
    return dict(widths=shapes,minimum_s=a,maximum_s=b,
                low_s=min(g["low"] for g in shapes.values()),high_s=max(g["high"] for g in shapes.values()),
                losses=sum(map(sum,stops.values())),attempts=sum(map(len,stops.values())),
                stress_outage=worst)


def difference(cheap,dear,parallel,band):
    """Mean time advantage, conditional on completed single readings.

    With reference body cost x, even full overlap takes at least
    max(x,E[T]). For proposal y, absent overlap costs y+E[U]. On a
    supported parallel edge the chord of max(y,u) across the observations
    upper bounds E[max(y,U)]. T and U may have different means. No
    independence across calls, limbs or layout votes is needed.
    """
    a,b,low,high=(band[k] for k in ("minimum_s","maximum_s","low_s","high_s"))
    if not 0<a<=low<=high<=b or not all(isfinite(k) and k>=0 for k in (cheap,dear,a,b)):
        raise ValueError("Invalid time envelope")
    if not parallel:
        bill=dear+high
    elif a==b:
        bill=max(a,dear)
    else:
        bill=(max(dear,a)*(b-high)+max(dear,b)*(high-a))/(b-a)
    return max(cheap,low)-bill
def residuals(history,opt):
    """Earlier first-of-three reads, followed by intact two-read histories.

    Use issue-time position class and number owed. The last read is
    charged on both paths and cancels only in this same-work comparison.
    Keep interruptions out of the service sample and in the joint loss.
    """
    from .clock_support import checked
    first=defaultdict(list)
    second=defaultdict(list)
    lost=0
    seen=set()
    for q in history.get("many_read_updates",()):
        if q["count"]!=3 or not q.get("from_outer") or q["images"]!=3:
            continue
        tag=q["group"],q["arm"],q["call"]
        if not tag[0] or tag in seen:
            return None
        seen.add(tag)
        if q["status"] in ("timeout","network_error"):
            lost+=1
            continue
        if (q["status"]!="continue" or type(q.get("continues_in_order")) is not bool
                or not 0<q["duration"]<=opt["service_bound"]):
            return None
        first[tag[0]].append((q["duration"],q["continues_in_order"]))
    if not checked(history,tuple("S%d"%i for i in range(1,7)),opt):
        return None
    aborted=0
    for row in history["read_pairs"]:
        if row["status"]=="complete":
            second[row["layout"]].append(row["times"])
        else:
            aborted+=1
    if min(len(first),len(second))<max(3,opt["min_rows"]):
        return None
    return first,second,lost/len(seen),aborted/len(history["read_pairs"])


def three(s,suggested,order,h,goals,opt):
    """Compare a first site using the actual number of outstanding IDs.

    Condition on single reads and the same service by slot. For the
    reference, every route is allowed full overlap and the fastest
    continuation. For the proposal, only a projected, funded short
    departure earns credit, and a switched next instruction has no
    first overlap. Both assignments of the remaining sites must be
    affordable. No state here constitutes permission to issue a move.
    """
    from . import many_released as route
    from itertools import permutations
    from statistics import mean
    if (len(order)!=3 or order!=route.available(s) or suggested not in order[1:]
            or not opt.get("measured_approach") or not opt.get("cover_both_tails")):
        return dict(why="outside-shape")
    traces=residuals(h,opt)
    prices=route.pricing(s,h,goals,opt)
    if not traces or not prices:
        return dict(why="missing-stage-evidence")
    first,second,early_loss,late_loss=traces
    edge,_,pics,common_loss,_=prices
    def path(seq):
        return [edge(x,y) for x,y in zip((s.at,)+seq,seq+("H",))]
    def risk(seq,switched):
        steps=path(seq)
        if not all(q and q[1] for q in steps) or not steps[0][2]:
            return None
        quote=route.approach_clock(s,seq,h,opt,steps[0],pics)
        funded=route.forecast_credits(s,seq,opt,approach=quote)
        paired=[bool(ok and v[2] and (not switched or j>0))
                for j,(v,ok) in enumerate(zip(steps[1:3],funded))]
        return dict(start=steps[0][1]+pics[1]+steps[3][1],
                    legs=[v[1]+pics[1] for v in steps[1:3]],paired=paired)
    opposite=(order[0],order[2],order[1])
    repair=route.booking(s,opposite,opt)
    plans=[risk(order,False),risk(opposite,True)]
    if not all(plans) or not repair["ok"]:
        return dict(why="unsupported-follow-up")
    # For each complete historical call use the paired elapsed difference.
    # No averaging before evaluating max(service, next movement).
    def gain(ref,t,index,plan):
        wait=plan["legs"][index]
        return max(0.,ref[index]-t)-max(0.,wait-(t if plan["paired"][index] else 0.))
    def worst(values):
        # Exclude a full layout as one block, even if heavily sampled.
        return min(mean(values),(sum(values)-max(values))/(len(values)-1))
    checks=[]
    for suffix in permutations(k for k in order if k!=suggested):
        compare=(suggested,)+suffix
        base=path(compare)
        if not all(base):
            return dict(why="missing-reference")
        ref=[q[0]+pics[0] for q in base[1:3]]
        start=base[0][0]+base[3][0]+pics[0]
        later=[]
        for plan in plans:
            # The terminal service is shared, including when it is the
            # second member of an interrupted sequence (loss handled below).
            values=[mean(gain(ref,t,1,plan) for t,_ in group) for group in second.values()]
            later.append(start-plan["start"]+worst(values))
        supported=[]
        switched=[]
        for group in first.values():
            def at(t,flip):
                return later[int(flip)]+gain(ref,t,0,plans[int(flip)])
            supported.append(mean(at(t,not ok) for t,ok in group))
            switched.append(mean(at(t,True) for t,_ in group))
        # As well as leave-one-out, switch one entire earlier scene's
        # continuation while retaining its timing, even if none switched.
        adverse=mean(supported)+min(y-x for x,y in zip(supported,switched))/len(supported)
        checks.append(dict(sequence=compare,expected_s=mean(supported),withdraw_s=worst(supported),
                           changed_next_s=adverse,other_order_s=mean(switched),
                           guarded_s=min(worst(supported),adverse)))
    raw=min(x["guarded_s"] for x in checks)
    # Same three owed reads. A common interruption erases the positive
    # gain. No assumption that failures are independent across requests.
    survival=max(0.,1.-max(common_loss,early_loss)-max(2*common_loss,late_loss))
    extra=opt.get("ordering_extra_risk",0.)
    if not isfinite(extra) or not 0<=extra<=1:
        return dict(why="invalid-risk")
    gross=raw*survival if raw>0 else raw
    fee=4*opt["compute_ms"]/1000.
    estimate=gross-fee-extra*s.remaining
    return dict(why="measured",gain_s=estimate,extra_risk=extra,retained=survival,fee_s=fee,
          pricing_rule="stage-sensitive",forecast=plans,alternatives=checks,opposite_proof=repair,
          groups=[len(first),len(second)],observed=[sum(map(len,c.values())) for c in (first,second)],
          longest_first_s=max(t for group in first.values() for t,_ in group),
          decision_extra_risk=max(0.,gross-fee-opt["margin"])/s.remaining,
          assumption="Successful single readings with a shared clock by slot. The first and second "
              "phases use different earlier layouts. A revoked grant, different reading width or "
              "an unavailable departure can change the forecast. No future map or reply is used.")
