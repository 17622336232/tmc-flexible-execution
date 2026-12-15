"""Price real ordered services on the same flight and one active service slot.

An episode is the sampling unit inside a layout. No future diagnosis,
current-layout clock, or simulated cost sample enters the history. Both
the role estimate and a stress that assigns the global upper duration to
all three-photo calls are retained. Compare against the stronger baseline.
"""
from collections import defaultdict
from itertools import combinations
from math import fsum,isfinite
from statistics import median

from .sweep import forward


def robust(grouped):
    """Omit each entire layout, including all of its repeated arms together."""
    per=[fsum(v)/len(v) for v in grouped.values()]
    if len(per)<2:
        raise ValueError("Insufficient layouts")
    return min(median(per),(sum(per)-max(per))/(len(per)-1))


def clock_source(state,costs,opt):
    """Borrow only response clocks of the same local skill.

    No station names, task labels, motion costs or end destination are
    copied. A new geometry, incomplete service history or changed support
    remains ineligible. Physical bounds always use the actual task.
    """
    from .mobile import distance
    n=len(state.order)
    if (not opt.get("transfer_ordered_clocks") or not opt.get("ordered_services")
            or not opt.get("symmetric_packets") or n not in (3,4,5)
            or state.at not in state.order or state.order[0]!="S1"
            or any(k not in costs.goals for k in state.order)):
        return n
    if any(not abs(distance(costs.goals[i],costs.goals[j])-2.)<=.01
           for i,j in zip(state.order,state.order[1:])):
        return n
    prefix=state.order[:state.order.index(state.at)]
    if not prefix:
        return n if state.facts else 6
    # No credits from a previous service. A late estimate may borrow the
    # unresolved suffix only after checking the actual single-read history.
    if (not opt.get("refresh_short_suffix") or len(prefix)>n-2 or state.images!=3
            or set(state.facts)!=set(prefix) or any(type(v) is not bool for v in state.facts.values())
            or len(costs.feedback)!=len(prefix)
            or any(not isinstance(v,(tuple,list)) or len(v)!=2 or v[0]!=key
                   or type(v[1]) not in (int,float) or not isfinite(v[1])
                   or not 0<v[1]<=opt["service_bound"] for key,v in zip(prefix,costs.feedback))):
        return n
    return 6


def indices(n,total):
    """Keep initial and terminal roles. Enumerate all ordered interior subsets."""
    if not 3<=n<=total<=6:
        raise ValueError("Clock roles outside supported row sizes")
    return tuple((0,)+middle+(total-1,) for middle in combinations(range(1,total-1),n-2))


def empirical_scenarios(state,h,minimum,*,source=None):
    n=len(state.order) if source is None else source
    if n!=6 or not 3<=len(state.order)<=n:
        return None
    samples=[]
    for row in h.get("ordered_fronts",()):
        if row["count"]!=n or row["status"]!="single":
            continue
        times=row["duration"]
        if (len(times)!=n or not row.get("group") or row.get("widths",[1]*n)!=[1]*n
                or any(not isfinite(v) or v<=0 for v in times)
                or not 0<=row["credit"]<=times[-1]):
            return None
        samples.append(row)
    if len({r["group"] for r in samples})<minimum:
        return None
    tails=h.get("terminal_triples",())
    if (len({r["group"] for r in tails})<minimum or
            any(not r["terminal"] or not r["ok"] or not isfinite(r["duration"])
                or r["duration"]<=0 or r["source"] not in ("mobile","fixed") for r in tails)):
        return None
    return samples,max(r["duration"] for r in tails),len({r["group"] for r in tails})


def continuation_upper(history,enabled):
    """Time from a grouped dispatch to a confirmed continuation.

    An observed post-record delay stays attached to the service that
    caused it. Do not charge two independent worst cases. This is an
    adverse scenario only, never an estimate of the chance of a follow-up.
    """
    costs={2:0.,3:0.}
    if not enabled:
        return costs
    observed=history.get("front_release_delays")
    if not isinstance(observed,list):
        return None
    for row in observed:
        if not isinstance(row,dict):
            return None
        width=row.get("width")
        if (type(width) is not int or width not in costs
            or not isinstance(row.get("group"),str) or not row["group"]
            or type(row.get("settled")) is not bool):
            return None
        if not row["settled"]:
            costs[width]=None
            continue
        if (any(type(row.get(k)) not in (int,float) or not isfinite(row[k]) or row[k]<=0
                for k in ("elapsed","service","followup"))
                or row["service"]+row["followup"]>row["elapsed"]+1.e-7):
            return None
        if costs[width] is not None:
            costs[width]=max(costs[width],row["elapsed"])
    return costs


def timeline(widths,legs,shot,clock,terminal,*,last_pair=None):
    """Build the same calendar as frontier_batches.forecast once per plan.

    The body can only shoot the spare and prepare the following packet.
    While it does, the single service slot runs. Neither starts the next
    question until both are done. Single clocks depend on the source trace.
    """
    if (not widths or len(legs)!=sum(widths)-1 or not isfinite(shot) or shot<=0
            or any(not isfinite(d) or d<=0 for d in legs)
            or any(k not in (1,2,3) for k in widths)):
        raise ValueError("Invalid ordered service stages")
    first=widths[0]-1
    base=sum(legs[:first])+shot*first
    time=base
    offset=0
    singles=[]
    for j,k in enumerate(widths):
        end=offset+k
        nxt=widths[j+1] if j+1<len(widths) else 0
        # One spare here and one at each nonterminal next-group bay.
        body=shot*max(1,nxt)+sum(legs[end-1:end-1+nxt])
        if k==1:
            singles.append((offset,body))
        else:
            service=terminal if k==3 and not nxt else clock[k]
            if k==2 and not nxt and last_pair is not None:
                service=max(service,last_pair)
            if not isfinite(service) or service<=0:
                raise ValueError("Invalid grouped service")
            time+=max(body,service)
        offset=end
    return time,tuple(singles)


def amount(plan,times):
    constant,singles=plan
    return constant+sum(max(times[i],body) for i,body in singles)


def adjust(state,costs,opt,values,legs,shot):
    """Require a positive gain even when the slowest service lands last.

    For the single-question baseline allow all adjacent movement except
    the first when the independent capacity check disallows it. Also show
    the fully parallel stress, even at an infeasible opening. Count actual
    terminal departures on matched trajectories or the optimistic pooled
    credit, whichever helps that baseline more in aggregate.
    """
    source=clock_source(state,costs,opt)
    support=empirical_scenarios(state,costs.prior,max(4,opt["min_rows"]),source=source)
    if not support or not values:
        # A new policy cannot take a shortcut on missing terminal evidence.
        return []
    samples,last,layouts=support
    extra=continuation_upper(costs.prior,opt.get("price_record_followups"))
    if extra is None:
        return []
    count=len(forward(state))
    if len(legs)!=count-1:
        raise ValueError("Flight service mismatch")
    # The global upper duration also includes the additional calibration.
    clock=dict(values[0]["worst_clock_s"])
    clock[3]=max(clock[3],last)
    projected=source!=len(state.order)
    keep=indices(len(state.order),source)
    table=[]
    for row in samples:
        paths=[]
        for pick in keep:
            t=[row["duration"][i] for i in pick[-count:]]
            ideal=sum(max(a,b) for a,b in zip(t,legs+[0.]))
            paths.append((t,ideal,min(t[0],legs[0])))
        table.append((row,paths))
    cost_by_group={}
    for v in values:
        widths=tuple(v["widths"])
        if sum(widths)!=count:
            raise ValueError("Different pending work")
        cells=defaultdict(lambda:defaultdict(list))
        prices=[]
        if extra.get(widths[-1],0.) is None:
            continue
        bound=max(last,extra[3] or 0.)
        normal=timeline(widths,legs,shot,clock,bound,last_pair=extra[2])
        high=timeline(widths,legs,shot,clock,max(clock[3],bound),last_pair=extra[2])
        # The surcharge on a terminal triple is independent of all
        # singleton prices and is paid exactly once.
        surcharge=high[0]-normal[0]
        for row,paths in table:
            # For each original observation, take the least favorable
            # difference over projections before giving the layout one vote.
            # An alternative projection never counts as another observation.
            quotes=[amount(normal,t) for t,_,_ in paths]
            prices.append(max(quotes))
            gap=min((ideal-price) for (_,ideal,_),price in zip(paths,quotes))
            t=paths[0][0]
            # At a late decision the next price may vary across alignments.
            # Do not use the first alignment to credit a different one.
            penalty=0. if v["opening_already_available"] else min(p[2] for p in paths)
            credits=[(row["credit"],"path"),(v["terminal_credit_s"],"pooled")]
            if (projected and opt.get("refresh_short_suffix")
                    and any(x is True for x in state.facts.values())):
                # The active evidence already releases a destination. As an
                # additional stress allow the reference its entire final wait.
                credits.append((t[-1],"released"))
            for credit,name in credits:
                ref=gap-min(t[-1],credit)
                cells["role-"+name][row["group"]].append(ref+penalty)
                cells["upper-"+name][row["group"]].append(ref+penalty-surcharge)
                cells["ideal-"+name][row["group"]].append(ref-surcharge)
        by={k:robust(h)*(1-v["shared_interruption"])-v["applied_cost_s"] for k,h in cells.items()}
        gain=min(w for k,w in by.items() if not k.startswith("ideal-"))
        ideal=min(w for k,w in by.items() if k.startswith("ideal-"))
        v.update(marginal_s=v["shared_s"],orders=len(cells["upper-path"]),terminal_sources=layouts,
                 role_upper_s=last,upper_s=clock[3],price_s=median(prices),timing_scenarios=by,
                 shared_s=gain,ideal_s=ideal,gap_threshold=(gain-opt["margin"])/state.remaining,
                 gain_s=gain-v["risk_delta"]*state.remaining,
                 shared_width_stress_s=gain-v["cross_width_risk"]*state.remaining,
                 assumption="One ordered path per sample, same return, conditional on successful service. "
                            "Also require the global worst clock and no measured additional loss.")
        if opt.get("price_record_followups"):
            v.update(continuation_upper_s=extra.get(widths[-1],0.),
                     terminal_stress_s=max(clock[3],bound) if widths[-1]==3 else
                        max(clock[2],extra[2]) if widths[-1]==2 else None)
        if projected:
            v.update(consumed_prefix=len(state.order)-count,service_source_count=source,actual_count=len(state.order),projections=len(keep),
                     source_episodes=len(samples),transfer="ordered-interior-worst-per-episode")
        cost_by_group[widths]=v
    return list(cost_by_group.values())
