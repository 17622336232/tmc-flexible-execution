"""Reprice the first issued close-up at the real, already reached pose.

The trip to this pose is a sunk cost. Old replies may authorize reordering
but can never grant a new close-up. No new query, path, field or photo is
synthesized. The ordinary GPT loop retains every subsequent decision.
"""
from math import isfinite
from time import monotonic,perf_counter

from .arrival import matches
from .mobile import State,detail,distance,shell
from .released_order import capacity,delegated


def choose(state,goal,goals,prior,opt,policy):
    """Both permutations pay all reads and the return to H.

    Reuse the completion reserve and empirical event envelope, including
    the loss of inter-ID overlap. Opposite ends of a row can make a
    farther first ID preferable. A geometric rule is retained as a control.
    """
    due=state.work()
    out=dict(suggested=goal,selected=goal,due=due,why="not-a-pair",evaluated=policy)
    if (len(due)!=2 or goal not in due or any(not k.startswith("D") for k in due)
            or state.at not in state.order or not {state.at,"H",*due}<=set(goals)):
        return out
    alternative=next(k for k in due if k!=goal)
    witness=capacity(state,alternative,opt)
    near=min(due,key=lambda k:(distance(goals[state.at],goals[k]),k!=goal))
    home=max(due,key=lambda k:(distance(goals[k],goals["H"]),k==goal))
    out.update(nearest=near,home_last=home,proof=witness,why=witness["why"])
    if not witness["ok"]:
        return out
    if policy in ("without-history","prefetch","nearest","home-last"):
        out.update(selected=home if policy=="home-last" else near,why=policy)
    elif policy=="flexed":
        from .many_released import estimate
        if opt.get("pair_read_clocks"):
            from .paired_return import price as quote
            price=quote(state,goal,alternative,prior,goals,opt)
            if opt.get("safe_pair_evidence"):
                from .clock_support import restrict
                price=restrict(state,goal,alternative,prior,goals,opt,price)
            # Outside the supported one-waypoint family retain the
            # existing multi-stop estimator, with no new overlap credit.
            # Never shop between estimates after observing a rejection.
            if price["why"] in ("unsupported-directed-transfer","insufficient-directed-evidence"):
                reason=price["why"]
                price=estimate(state,goal,(alternative,goal),prior,goals,opt)
                price.update(unmatched_pairs=reason)
        else:
            price=estimate(state,goal,(alternative,goal),prior,goals,opt)
        out.update(price=price,why=price["why"])
        if price["why"]=="measured":
            out.update(why="retain")
            if (isfinite(price["gain_s"]) and price["gain_s"]>opt["margin"]
                    and price["extra_risk"]==0.):
                out.update(selected=alternative,why="whole-return")
    else:
        out.update(why="unchanged")
    return out


def apply(loop,job,reply,before,move,names):
    """Only after the final complete, current and unchanged release.

    This function handles the case where the *suggestion* is unchanged
    but another ID is newly available. An explicit new instruction
    follows the existing redirect rule. A denied optional hop falls back
    to the same suggestion only if the original situation still holds.
    """
    from .return_join import perform
    r=loop.robot
    ledger=r.ledger
    opt=loop.options
    via,at,goal=move["via"],move["at"],move["target"]
    action=reply["action"]
    cert=getattr(job,"provisional_proof",None)
    added=[detail(k) for k in names if ledger.facts.get(k) is True]
    if (not opt.get("price_future_order") or not opt.get("released_order")
            or not opt.get("rejoin_on_reply") or opt.get("disable_released_order")
            or not opt.get("renew_return_budget") or loop.method=="common"
            or not cert or not cert["ok"] or len(added)!=1 or goal in added
            or not before.on_order or not before.on_owed):
        return False
    new=added[0]
    tick=perf_counter()
    facts=ledger.facts
    def state():
        return State(ledger.offer,ledger.facts,via,0.,r.execution_deadline_monotonic-monotonic(),
              loop.model.request_budget.limit-loop.model.calls,0,r.motion_limit-r.flight.motion)
    def current():
        return (r.intent==before and r.resolve(action.get("goal"))==goal and r.active()==via
            and job.valid(loop) and r.fresh() and ledger.facts==facts and not job.lost
            and not job.following() and not loop.recovery_due and not loop.front_repairs
            and not loop.held and not loop.retained and not loop.repair_front and not loop.standby
            and not loop.ids.debt and not loop.ids.active and not loop.ask_held
            and r.scene["catalog"]["scene_conditions"].get("dynamic") is False
            and delegated(before,r.intent,ledger,action,reply,at,goal,monotonic())
            and {v.name for v in ledger.outstanding}=={goal,new}
            and all(ledger.rows[k]["evidence_image_id"]==v for k,v in names.items())
            and not any(z["key"] in (goal,new) for z in r.flight.frames.values())
            and matches(r.snapshot(),r.flight.goals[via]))
    if not current():
        return False
    original=state()
    mode="nearest" if opt.get("nearest_only") else loop.policy_method
    d=choose(original,goal,r.flight.goals,r.costs.prior,opt,mode)
    proposed=d["selected"]
    budget=opt["compute_ms"]/1000.
    entry=dict(step=loop.step,at=at,via=via,proposed=proposed,mode=mode,
        left_s=original.remaining,left_motion=original.motion_left,left_sends=original.sends,
        sources={k:ledger.rows[shell(k)]["evidence_image_id"] for k in (goal,new)})
    gate={}
    def paid():
        now=state()
        witness=capacity(now,new,opt)
        if not (current() and now.sends==original.sends and witness["ok"]):
            return False
        d.update(proof=witness)
        gate.update(checked=monotonic(),compute_s=perf_counter()-tick)
        return gate["compute_s"]<=budget
    def log(selected,reason):
        stamp=gate.get("checked",monotonic())
        duration=gate.get("compute_s",perf_counter()-tick)
        d.update(selected=selected,why="calculation-limit" if duration>budget else reason)
        r.log("landed-order",checked=stamp,compute_s=duration,**entry,**d)
    try:
        if not current():
            raise RuntimeError("Unverified state after order comparison")
        if proposed!=new or perf_counter()-tick>budget:
            log(goal,d["why"])
            return False
        if not r.single_leg(new) or not paid():
            if not current():
                raise RuntimeError("Lost initial pose after denied order")
            log(goal,"not-admitted")
            return False
        # Check the map again immediately before movement. Keep a single
        # compute charge through that check, never charge the actual flight.
        gate.clear()
        feedback=perform(loop,job,via,new,before,admission=paid)
        if feedback is None:
            if not current():
                raise RuntimeError("Lost initial pose after denied order")
            log(goal,"admission-changed")
            return False
    except (ValueError,RuntimeError) as error:
        log(None,"unconfirmed")
        r.log("packet-stage-failed",**move,requested=new,error_type=type(error).__name__)
        raise
    began=gate["checked"]
    log(new,d["why"])
    job.direct_feedback=feedback
    job.actual_goal=new
    job.provisional=None
    loop.packet_tail=ledger.offer
    loop.survey_tail=loop.survey_tail.union(d["due"])
    r.log("packet-stage-reordered",**move,requested=new,sources=names,began=began,added=added,
          owed=[x.name for x in ledger.outstanding])
    return True
