"""A reversible single leg while two released readings share one live call."""
from dataclasses import replace
from math import isfinite
from time import monotonic,perf_counter

from .arrival import first_observed
from .detail_pair import route,witness
from .inbound import hops
from .mobile import State,shell
from .transit import savings


def bound(s,first,second,target,via,book,opt,misses):
    """Charge even a complete withdrawal before continuing the booked suffix.

    One request is already reserved. At the second camera position the
    first-to-second flight and second exposure have already happened.
    All later omissions, even a different repair order, remain reserved.
    """
    if (s.at!=second or not s.shutter or first==second or target in (first,second)
            or not book or not book[0] or book[0][0]!=target
            or any(not isfinite(t) or t<0 for t in (s.age,s.sends,s.remaining,s.motion_left))
            or s.age>=opt["service_bound"] or type(misses) is not int or not 0<=misses<=3):
        return dict(ok=False,why="invalid-boundary")
    before=replace(s,at=first,sends=s.sends+1)
    left=route(before)
    if len(left)<3 or left[:3]!=(first,second,target):
        return dict(ok=False,why="not-released")
    if via!=target:
        if via not in s.order or not min(int(second[1:]),int(target[1:]))<int(via[1:])<max(int(second[1:]),int(target[1:])):
            return dict(ok=False,why="not-a-shared-leg")
    m,c,p=(opt[k+"_bound"] for k in ("move","check","photo"))
    paid=hops(first,second)
    # Put back the bound of the completed portion only to reconstruct
    # the original witness. Admission below uses live remaining resources.
    cost=paid*(m+c)+p+c
    full=witness(replace(before,remaining=s.remaining+cost,motion_left=s.motion_left+paid*m),
                 ((first,second),)+tuple(book),opt,misses)
    if "seconds" not in full:
        return dict(ok=False,why="changed-booking")
    # If the pair was incomplete or requested another action, first restore
    # the previous position, then apply the same repair procedure. No overlap
    # credit or refunded query is taken in this admissibility bound.
    undo=hops(via,second)
    t=full["seconds"]-cost+(1+undo)*(m+c)+2*c
    movement=full["motion"]-paid*m+(1+undo)*m
    req=full["sends"]-1
    why=("requests" if req>s.sends else "time" if t>=s.remaining else
         "motion" if movement>=s.motion_left else "covered")
    return dict(ok=why=="covered",why=why,seconds=t,motion=movement,sends=req,
                restore_legs=undo,repair=misses,extra_confirmation=True,branches=full["branches"])


def pending(loop,model,ask,signal,order,facts,data):
    """A transport interruption must not hide an already-started move."""
    from concurrent.futures import ThreadPoolExecutor
    model.dispatch_signal=signal
    moved=reply=None
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            f=pool.submit(ask)
            while not f.done() and not signal.wait(.005):
                pass
            if signal.is_set() and not f.done():
                moved=candidate(loop,signal,f,order,facts,data)
            try:
                reply=f.result()
            finally:
                if moved:
                    settle(loop,moved,reply,data,order)
        return reply
    finally:
        model.dispatch_signal=None


def delegated(loop,order):
    if not loop.options.get("guarded_detail_route"):
        return True
    from .detail_route import authorized,same_scope
    grant=loop.ids.attached_grant
    active=loop.robot.intent
    return bool(loop.options.get("guarded_pair_leg") and grant and grant.on_pair_leg
        and active.on_pair_leg and authorized(grant) and same_scope(grant,active)
        and grant.order==order==loop.ledger.offer and not loop.ledger.conflict and not loop.ledger.violations
        and loop.robot.scene["catalog"]["scene_conditions"].get("dynamic") is False)


class Superseded(Exception):
    """The answer crossed the proposed departure before dispatch."""


def candidate(loop,signal,task,order,facts,amended):
    """No route or authorization is inferred from the unreturned answer."""
    begin=perf_counter()
    policy=loop.ids
    if (task.done() or not delegated(loop,order) or not policy.active or not policy.book or policy.debt or policy.blocked
            or not loop.options.get("pair_motion") or not order or loop.held or loop.retained
            or loop.recovery_due or loop.ask_held):
        return None
    r=loop.robot
    flight=r.flight
    target=policy.book[0][0]
    sources=amended.get("pending_details") or ()
    if len(sources)!=2:
        return None
    a,b=[row["station"] for row in sources]
    if (a!=policy.active[0]["key"] or b!=policy.active[2]["key"]
            or policy.active[0]["image_id"]!=sources[0]["image_id"]
            or amended["current_image_id"]!=sources[1]["image_id"]
            or any(facts.get(shell(k)) is not True or k in facts for k in (a,b,target))
            or not r.fresh() or r.active()!=b or not loop.ledger.permits(target)
            or loop.ledger.conflict or loop.ledger.violations
            or any(v["key"]==target for v in flight.frames.values())):
        return None
    try:
        first=first_observed(r.snapshot()["position"],flight.goals[target],flight.visited,flight.platform.check_goal)
    except (ValueError,RuntimeError):
        return None
    via=first[0] if first else target
    now=monotonic()
    state=State(order,facts,b,now-signal.sent_at,r.execution_deadline_monotonic-now,
                loop.model.request_budget.limit-loop.model.calls,3,r.motion_limit-flight.motion,
                verified_finish=r.intent.on_finish)
    proof=bound(state,a,b,target,via,policy.book,loop.options,policy.misses)
    yes=proof["ok"] and loop.policy_method=="without-history"
    estimate={}
    if proof["ok"] and loop.policy_method=="flexed":
        estimate=savings(r.costs.prior.get("nonterminal_id_clocks",()),state.age,r.costs.travel(b,via),
                         r.costs.travel(via,b),loop.options["compute_ms"]/1000.,loop.options["min_rows"])
        yes=estimate["reason"]=="matched" and estimate["gain"]>loop.options["margin"]
    spent=perf_counter()-begin
    if monotonic()-signal.sent_at>loop.options["compute_ms"]/1000.:
        yes=False
    info=dict(step=loop.step,origin=b,first=a,via=via,target=target)
    r.log("id-leg-choice",**info,proof=proof,estimate=estimate,compute_s=spent,age=state.age,
          selected="travel" if yes else "wait")
    if (not yes or task.done() or not delegated(loop,order) or r.active()!=b or not r.fresh() or loop.ledger.facts!=facts
            or loop.ledger.offer!=order or loop.ledger.conflict or loop.ledger.violations
            or loop.model.request_budget.limit-loop.model.calls!=state.sends or not loop.ledger.permits(target)
            or first and flight.visited.get(via)!=first[1]
            or proof["seconds"]>=r.execution_deadline_monotonic-monotonic()
            or proof["motion"]>=r.motion_limit-flight.motion or task.done()):
        return None
    from .sweep_runtime import boundary
    guarded=loop.options.get("guarded_pair_leg")
    def still_live():
        # The worker may still be persisting a completed or revoked answer.
        # Check the *observable return*, not just the worker-finished flag.
        return (not task.done() and delegated(loop,order) and r.active()==b and r.fresh()
                and loop.ledger.facts==facts and loop.ledger.offer==order
                and not loop.ledger.conflict and not loop.ledger.violations and loop.ledger.permits(target)
                and not any(v["key"]==target for v in flight.frames.values())
                and loop.model.request_budget.limit-loop.model.calls==state.sends
                and (not first or flight.visited.get(via)==first[1])
                and proof["seconds"]<r.execution_deadline_monotonic-monotonic()
                and proof["motion"]<r.motion_limit-flight.motion
                and boundary(loop) is None and not task.done())
    r.log("id-leg-start",**info,sent=signal.sent_at)
    if getattr(flight,"provisional_guard",None) is not None:
        raise RuntimeError("Nested provisional departure")
    try:
        if task.done() or (guarded and not still_live()):
            raise Superseded
        if guarded:
            flight.provisional_guard=still_live
        if first:
            t=monotonic()
            flight.move(via,single=True,waypoint=first[1])
            r.costs.update(b,via,monotonic()-t)
        else:
            r.move(target,single=True)
    except Superseded:
        r.log("id-leg-cancelled",**info)
        return None
    finally:
        if guarded:
            flight.provisional_guard=None
    if r.active()!=via or not r.fresh():
        raise RuntimeError("Unconfirmed leg on a two-ID request")
    r.log("id-leg-end",**info)
    return info


def settle(loop,moved,reply,amended,order):
    """Keep useful movement only after two properly bound receipts and assent."""
    r=loop.robot
    ledger=loop.ledger
    action=(reply or {}).get("action") if isinstance(reply,dict) else {}
    goal=r.resolve(action.get("goal")) if isinstance(action,dict) and action.get("type")=="move" else None
    at=moved["origin"]
    if not r.fresh() or r.active()!=moved["via"] or ledger.conflict or ledger.violations:
        raise RuntimeError("State changed on an authorized transfer")
    good=all(ledger.rows.get(item["station"],{}).get("evidence_image_id")==item["image_id"]
             for item in amended["pending_details"])
    if (good and goal==moved["target"] and not reply.get("report") and goal not in ledger.facts
            and action.get("immediate",False) is False and delegated(loop,order)
            and ledger.permits(goal) and ledger.offer==order):
        r.log("id-leg-continued",**moved)
        return
    if not ledger.permits(at):
        raise RuntimeError("Restoration authorization lost")
    r.log("id-leg-restore",**moved)
    r.move(at)
    from .arrival import matches
    actual=r.snapshot()
    if r.active()!=at or not r.fresh() or not matches(actual,r.flight.goals[at]):
        raise RuntimeError("Could not restore a pending-ID origin")
    r.log("id-leg-restored",**moved,actual=actual,goal=r.flight.goals[at])
