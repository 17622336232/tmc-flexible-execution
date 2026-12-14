"""Symmetric stress of packet interruptions at the first survey.

Forecast durations on the already supported, successfully bound jobs.
A verified no-return timeout contributes to *both* shared and size-specific
outage checks. An incomplete returned answer cannot become that timeout.
Counts are observations, not an independent-trial confidence statement.
"""
from collections import Counter
from math import prod,isfinite


def validated(h,minimum):
    by={}
    def collect(group,k,failed):
        by.setdefault(group,Counter())[k,failed]+=1
    prior=dict(h)
    for r in h.get("mobile",()):
        if r["role"]!="S" or r["n"] not in (2,3) or r["block"].endswith("/original"):
            continue
        if (not isinstance(r.get('block'),str) or not r['block'].split('/')[0]
                or not isfinite(r["duration"]) or r["duration"]<=0
                or r["status"] not in ("complete","timeout","network_error")
                or r["status"]=="complete" and type(r.get("outcome")) is not bool
                or r["status"]!="complete" and r.get("outcome") is not None):
            return None
        collect(r["block"].split("/")[0],1,r["status"]!="complete")
    for k,name in ((2,"adjacent_surveys"),(3,"triple_surveys")):
        success=[]
        for q in h.get(name,()):
            live=q.get("source_kind")=="returned-packet"
            if (live and not {"returned","status","binding"}.issubset(q)
                    or len(q["sources"])!=k or len(set(q["sources"]))!=k
                    or not isfinite(q["duration"]) or q["duration"]<=0):
                return None
            ok=(q["ok"] is True and q.get("binding",True) is True and
                q.get("returned",True) is True and q.get("status","bound")=="bound")
            expired=(live and q.get("status")=="deadline" and q.get("returned") is False
                and "binding" in q and q["binding"] is None and q["ok"] is False
                and 44.5<=q["duration"]<=45.5)
            if not ok and not expired:
                return None
            if live:
                if not isinstance(q.get("group"),str) or not q["group"]:
                    return None
                collect(q["group"],k,expired)
            if ok:
                success.append(q)
        if len(success)<minimum:
            return None
        prior[name]=success
    return prior,by


def counts(by):
    all_groups=sum(by.values(),Counter())
    result=[]
    for key in [None]+sorted(by):
        tally=all_groups if key is None else all_groups-by[key]
        available={k:sum(tally[k,f] for f in (False,True)) for k in (1,2,3)}
        failed={k:tally[k,True] for k in (1,2,3)}
        result.append((key,available,failed))
    return result


def stress(widths,samples,*,minimum=4):
    """No credit for fewer requests when comparing failures.

    Common failure risk cancels. The other scenario compounds observed
    interruptions per issued job. Joint leave-one-layout-out deletion
    preserves the association of the three denominators and clock periods.
    """
    if not widths or any(type(k) is not int or k not in (1,2,3) for k in widths):
        raise ValueError("Invalid grouped service schedule")
    n=sum(widths)
    details=[]
    for omitted,capacity,failure in samples:
        required={1,*widths}
        if any(not 0<=failure[k]<=capacity[k] for k in required):
            raise ValueError('Inconsistent number of interrupted requests')
        if any(capacity[k]<minimum for k in required):
            details.append(dict(omit=omitted,supported=False))
            continue
        ok={k:1-failure[k]/capacity[k] for k in required}
        reference=ok[1]**n
        trial=prod(ok[k] for k in widths)
        details.append(dict(omit=omitted,reference=1-reference,grouped=1-trial,
                  penalty=max(0.,reference-trial) if reference-trial>1e-12 else 0.,supported=True))
    valid=[r for r in details if r["supported"]]
    if not valid:
        return dict(supported=False,why="no-eligible-partition",cases=details)
    bad=max(valid,key=lambda v:v["penalty"])
    return dict(supported=len(valid)==len(details),full=details[0],maximum=bad["penalty"],
                witness=bad["omit"],unsupported=sum(not v["supported"] for v in details),cases=details)


def adjust(state,costs,opt,proofs):
    """Re-use the prior cost model with measured clocks, replace its risk term once."""
    from copy import copy
    from .frontier_batches import valuation
    minimum=max(4,opt["min_rows"])
    pair=validated(costs.prior,minimum)
    if not pair or not opt.get("ordered_services") or opt.get("pool_group_outages"):
        return []
    clocks,by=pair
    samples=counts(by)
    _,n,f=samples[0]
    if not sum(n.values()):
        return []
    common=max(costs.prior.get("entry_outage",0.),sum(f.values())/sum(n.values()))
    if not isfinite(common) or not 0<=common<=1:
        return []
    # Reuse settled service samples for timing only. All lost requests,
    # including triples, enter the following common and excess terms.
    c=copy(costs)
    c.prior=dict(clocks,entry_outage=common)
    old=valuation(state,c,dict(opt,symmetric_packets=False),proofs)
    results=[]
    for prior in old:
        stats=stress(prior["widths"],samples,minimum=minimum)
        if not stats["supported"]:
            continue
        excess=min(1.,stats["maximum"]+opt.get("front_extra_risk",0.))
        note={k:v for k,v in stats.items() if k!="cases"}
        results.append(dict(prior,risk_delta=excess,packet_stress=note,
               gain_s=prior["shared_s"]-state.remaining*excess,
               shared_width_stress_s=prior["shared_s"]-state.remaining*excess,
               cross_width_risk=stats["maximum"],support_counts=n,failures=f,
               assumption="Successful historical durations. Common shock plus adverse empirical "
                          "job-size risk across joint layout deletions. No estimated reliability bonus."))
    return results
