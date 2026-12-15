"""Reconsider at a real return boundary after a speculative departure.

No change to the underlying technical task. All candidate continuations
consume the same remaining questions, photos and final pose. Reuse the
standing order and compare it with two legal implementations of going
back. No ongoing request and no new source of task authorization here.
"""
from dataclasses import replace
from math import isfinite
from time import perf_counter

from .dual_sensor import opposite
from .paired_choice import certificate,steps


def reconsider(plan,facts,origin,frame,costs,options,*,direct=False,defer=False):
    """Compare movement for matching residual work over every unresolved case.

    A movement estimate is a serial continuation estimate. Do not bill a
    future overlap as a present benefit. This does not certify a speedup.
    The caller separately authenticates the actual returned image and epoch.
    """
    tick=perf_counter()
    here=frame.at
    result={"selected":"restore","proof":{"ok":False},"origin":origin,"current":here}
    def end(why):
        result.update(why=why,compute_s=perf_counter()-tick)
        if result["compute_s"]>=options["compute_ms"]*.001:
            result.update(selected="restore",why="calculation-limit")
        return result
    if (frame.pending or plan.gated is not True or not plan.advance or plan.named or plan.collective
            or plan.batch or plan.combine_follow or not plan.finish or origin not in plan.order
            or here not in plan.order or here in facts or facts.get(origin) is not True):
        return end("not-a-returned-local-gate")
    then=plan.next(facts,False)
    if then!=(opposite(origin),) or plan.next(facts,True)!=(here,):
        return end("changed-task-or-station")
    next_site=then[0]
    result.update(due=next_site)
    goals=costs.goals
    # The real move interface may use observed intermediate stops. Charge
    # its full normal bound even if a direct segment passes the map check.
    count=steps(goals,here,next_site)
    motion=count*options["move_bound"]
    reserve=options["compute_ms"]*.001
    time=reserve+motion+count*options["check_bound"]
    back=costs.travel(here,origin)+costs.travel(origin,next_site)
    straight=costs.travel(here,next_site)
    if not all(isfinite(v) and v>0 for v in (back,straight)):
        return end("no-cost")
    margin=options["margin"]+reserve
    if direct and back-straight>margin and frame.seconds>time and frame.motion>motion:
        projected=replace(frame,at=next_site,motion=frame.motion-motion,seconds=frame.seconds-time)
        proof=certificate(plan,facts,False,projected,goals,options)
        if proof["ok"]:
            result.update(selected="direct",proof=proof,access_gain_s=back-straight,
                          access_bound_s=motion)
    if not (defer and plan.delay and frame.seconds>reserve):
        return end("standing-order")
    own=certificate(plan,facts,True,replace(frame,seconds=frame.seconds-reserve),goals,options)
    if not own["ok"]:
        return end("no-reordered-continuation")
    # All following observations, service widths and return requirements
    # must match as a multiset. Never delete a triggered inspection.
    out=[]
    def travel(start,route):
        visits=[k for group in route for k in group]+["H"]
        return sum(costs.travel(a,b) for a,b in zip([start]+visits,visits))
    for possibility in plan.active_bits(facts):
        original=plan.route(facts,possibility,False)
        deferred=plan.route(facts,possibility,True)
        if (sorted(original)!=sorted(deferred) or original[0]!=then or deferred[0]!=(here,)
                or then not in deferred):
            return end("different-material")
        # Even when a direct hop is not currently certified, give the
        # reference that lower price for this comparison.
        gain=min(back,straight)+travel(next_site,original[1:])-travel(here,deferred)
        if not isfinite(gain):
            return end("no-cost")
        out.append(gain)
    result.update(branches=len(out),minimum_travel_gain_s=min(out))
    if min(out)>margin:
        result.update(selected="postpone",proof=own)
    return end("all-remaining-branches")
