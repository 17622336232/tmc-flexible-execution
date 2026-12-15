"""Decide whether to complete an independent survey before requesting a reading.

Scope is defined by an actual GPT offer, the live evidence ledger and the
four-image transport ceiling. No camera or task-specific answer enters the
cost comparison. The ordinary continuation stays available on rejection.
"""
from collections import defaultdict
from itertools import permutations
from math import isfinite
from statistics import median
from time import perf_counter

from .frontier_batches import continuation,scope,shape
from .inbound import hops
from .mobile import detail
from .role_timing import clock_source,empirical_scenarios,indices,robust
from .sweep import forward


def whole(s,costs,opt,intent,method):
    """Price a single four-view request against already overlapped single reads.

    Use the most adverse measured whole-read time. Give the single reader
    an ideal early departure on each leg and the whole last wait if any
    detail could already be released. The recovered terminal itinerary is
    shared only with express permission for the same record-only reply.
    """
    start=perf_counter()
    result=dict(selected="single",at=s.at,proof={"ok":False})
    def finish(why):
        result.update(why=why,compute_s=perf_counter()-start)
        if result["compute_s"]>opt["compute_ms"]/1000:
            result.update(selected="single",why="calculation-limit")
        return result
    path=forward(s)
    if (method not in ("flexed","without-history") or not intent.on_survey
            or intent.order!=s.order or not scope(s,opt) or len(path)!=4
            or s.at!=path[0] or any(k.startswith("D") for k in s.work())):
        return finish("no-survey-authorization")
    reserve=continuation(s,opt)
    proof=shape(s,opt,(4,),reserve,whole=True)
    proof["whole"]=True
    result.update(proof=proof,target=path[1])
    if not proof["ok"]:
        return finish("joint-"+proof["why"])
    if method=="without-history":
        result.update(selected="combine")
        return finish("authorized-without-price")
    # A singleton empty suffix has no detail itinerary to delegate. Unlike
    # an unknown suffix, it admits no movement during the final read. A
    # record-only continuation still needs an actual return grant.
    terminal_only=s.collective_tails==((),)
    if terminal_only:
        if not intent.on_finish or not s.verified_finish:
            return finish("unpriced-record-continuation")
    elif not intent.after_survey or not s.collective_tails and not intent.on_finish:
        return finish("unpriced-record-continuation")
    minimum=max(opt["min_rows"],4)
    observed=costs.prior.get("whole_surveys",())
    if (len(observed)<minimum or len(set(r["group"] for r in observed))!=len(observed)
            or any(not r["valid"] or not r["usable"] or not isfinite(r["seconds"])
                   or not 0<r["seconds"]<=opt["service_bound"] for r in observed)):
        return finish("no-complete-history")
    if terminal_only:
        # One independent matched single per prior layout. No need to
        # borrow the ordering or a possible return leg of another task.
        if (len(observed)!=len(path) or any(r.get("kind")!="multi-field"
                or type(r.get("single")) not in (int,float) or not isfinite(r["single"])
                or not 0<r["single"]<=opt["service_bound"] for r in observed)):
            return finish("no-matched-terminal-history")
    else:
        source=clock_source(s,costs,opt)
        sample=empirical_scenarios(s,costs.prior,minimum,source=source)
        if not sample:
            return finish("no-single-clock")
    if not costs.shots:
        return finish("no-shutter-clock")
    shot=median(costs.shots)
    legs=[costs.front_duration(a,b,minimum)+shot for a,b in zip(path,path[1:])]
    if (not 0<shot<=opt["photo_bound"] or any(not shot<t<=opt["move_bound"]+shot for t in legs)):
        return finish("unpriced-movement")
    # Over all consistent historical projections, keep the fastest singles.
    # The old task's stopping time, outcomes and route are never projected.
    blocks=defaultdict(list)
    if terminal_only:
        # Charge the last response in full. Give sequential reads the
        # fastest assignment of observed service times to the measured legs.
        # These are timing sensitivities, not 24 independent task trials.
        times=tuple(r["single"] for r in observed)
        prices=[sum(max(a,b) for a,b in zip(order,legs))+order[-1]
                for order in permutations(times)]
        baseline=min(prices)
        result.update(finish_after_all=True,alternate_single_upper_s=max(prices),
                      permutations_checked=len(prices))
        layouts=len(observed)
    else:
        for r in sample[0]:
            price=[]
            for keep in indices(len(s.order),source):
                times=[r["duration"][i] for i in keep[-len(path):]]
                last=times[-1] if s.collective_tails else 0.
                price.append(sum(max(a,b) for a,b in zip(times,legs))+last)
            blocks[r["group"]].append(min(price))
        baseline=robust(blocks)
        layouts=len(blocks)
    hold=sum(legs)+3*shot
    maximum=max(r["seconds"] for r in observed)
    overhead=opt["compute_ms"]/1000
    saved=baseline-hold-maximum-overhead
    result.update(single_reference_s=baseline,motion_and_spares_s=hold,
                  measured_upper_s=maximum,gain_s=saved,prior_layouts=layouts,
                  latest_profitable_group_s=baseline-hold-overhead-opt["margin"],
                  group_layouts=len(observed),permitted_terminal_overlap=not bool(s.collective_tails),
                  risk_note="Conditional on valid readings. Reject measured extra losses. Small-sample risk remains.")
    if saved>opt["margin"]:
        result.update(selected="combine")
        return finish("supported-whole")
    return finish("keep-overlapped-singles")


def follow(prior,now,reply,book,old,at,shown,remaining,motion,slots,opt):
    """Use one explicit continuation, never synthesize a priority or a grant.

    An order maps *all* sites to an ordered subsequence only after landing
    the final survey judgment. No ranking is inferred from any label.
    """
    if (not prior.after_survey or prior!=now or prior.order!=book.offer
            or not book.schema or book.schema.max_surveys<4 or book.conflict or book.violations
            or set(prior.after_survey)!=set(book.sites) or len(prior.after_survey)!=len(book.sites)
            or at not in book.sites or at in old or any(k not in book.facts for k in book.sites)
            or reply.get("report") is not None or not isinstance(reply.get("action"),dict)
            or reply["action"].get("type")!="record" or reply["action"].get("immediate") is True
            or set(reply["action"])-{"type","immediate"} or "immediate" in reply["action"]
            and reply["action"]["immediate"] is not False):
        return None
    due=[n.name for n in book.outstanding]
    order=[detail(k) for k in prior.after_survey if detail(k) in due]
    if not order or set(due)!=set(order) or any(not book.permits(k) for k in order):
        return None
    current=[k for k in book.sites if k not in old]
    rows=reply.get("records")
    if (not isinstance(rows,list) or len(rows)!=len(current) or not all(isinstance(r,dict) for r in rows)
            or any(book.rows[k]["evidence_image_id"] not in shown for k in current)):
        return None
    # An unbound, malformed or second claim in the same reply is not consent.
    for k in current:
        if sum(all(r.get(key)==value for key,value in book.rows[k].items())
               and bool(book.schema.fields(r,book.sites)) for r in rows)!=1:
            return None
    if not all(isfinite(t) and t>0 for t in (remaining,motion,slots)):
        return None
    # Price a conservative, serial completion, one fresh repair and a final
    # confirmation. The main executive still validates the next map leg.
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    transfers=sum(hops(i,j) for i,j in zip([at]+order,order))
    n=len(order)+2
    travel=m*transfers+h
    duration=(m+c)*transfers+h+n*(p+a+2*c)+opt["compute_ms"]/1000
    if travel>=motion or duration>=remaining or n>slots:
        return None
    return dict(site=order[0],authorized=order,new=current,seconds=duration,motion=travel,sends=n)
