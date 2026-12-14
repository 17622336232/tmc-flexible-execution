"""After dispatch, use one previously released inspection on the way.

The ordinary next target is not directly admitted. The first two jobs
in an already released return can be swapped under the new broad grant.
This is not a flight planner. Every movement uses the ordinary platform.
"""
from itertools import permutations
from math import isfinite
from statistics import median,mean
from collections import defaultdict
from time import perf_counter,monotonic
from .mobile import shell
from .inbound import hops
from .arrival import matches


def opportunity(s):
    if (not s.shutter or len(s.order)!=6 or s.at not in s.work() or not s.at.startswith("D")
            or s.order!=tuple("S%d"%i for i in range(1,7))
            or any(type(s.facts.get(k)) is not bool for k in s.order)
            or any(not isfinite(x) or x<0 for x in (s.remaining,s.sends,s.motion_left,s.age))):
        return ()
    todo=tuple(k for k in s.work() if k!=s.at)
    if len(todo)<2 or any(s.facts.get(shell(k)) is not True for k in todo):
        return ()
    here,first,second=(int(k[1:]) for k in (s.at,*todo[:2]))
    return todo if here<second<first else ()


def recovery(s,opt):
    """Pay for the single pending move and return plus *any* later order.

    Three local single-field omissions can be paid, either here or later.
    Only the outbound direct flight is known; the reverse need not be.
    """
    todo=opportunity(s)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if not todo or not all(isfinite(v) and v>0 for v in (m,p,a,h,c)) or s.age>=a:
        return dict(ok=False,why="out-of-scope")
    target=todo[1]
    def length(x,order):
        return sum(hops(u,v) for u,v in zip((x,)+order,order))
    undo=hops(target,s.at)
    back=undo+max(length(s.at,seq) for seq in permutations(todo))
    onward=max(length(target,seq) for seq in permutations(k for k in todo if k!=target))
    reserve=max(back,onward)
    sends=len(todo)+4
    time=max(a-s.age,m+p+2*c)+c+reserve*(m+c)+sends*(a+p+2*c)+h+2*c
    flight=(reserve+1)*m+h
    reason=("requests" if s.sends<sends else "time" if s.remaining<=time else
            "motion" if s.motion_left<=flight else "covered")
    return dict(ok=reason=="covered",why=reason,seconds=time,motion=flight,sends=sends,
            undo=undo,back=back,onward=onward,repairs=3,extra_confirmation=True)


def costs_for(s,paths,costs):
    """Committed rolling continuation with no future overlap credit.

    Both policies pay for the same set of single-ID reads using the same
    role estimates. One default is released in descending order, the
    other commits the first two of those in reverse. The comparison is
    conditional on the ordinary controller accepting the rest of the plan.
    """
    estimates=costs.prior.get("release_routes",{}).get(str(len(s.order)),{})
    result=[]
    for path in paths:
        adverse=[]
        ordinary=[]
        for origin,dest in zip((s.at,)+path,path+("H",)):
            forecast=costs.travel(origin,dest)
            current=estimates.get(origin+">"+dest,{})
            if current.get("failed") or not isfinite(forecast) or forecast<=0:
                return None
            ordinary.append(forecast)
            if current.get("groups",0)>0:
                adverse.append(max(current["max"],forecast) if result else min(current["min"],forecast))
            else:
                adverse.append(forecast)
        result.append((sum(ordinary),sum(adverse)))
    return result


def value(s,costs,opt):
    seq=opportunity(s)
    if not seq or not costs.shots:
        return dict(why="out-of-scope")
    changed=(seq[1],seq[0])+seq[2:]
    paths=costs_for(s,(seq,changed),costs)
    if not paths:
        return dict(why="missing-costs")
    # Include even a competitor that waits and then takes the same order.
    extra=max(0.,*(b-a for a,b in zip(*paths)))
    shutter=median(costs.shots)
    forward=costs.travel(s.at,seq[1])+shutter
    undo=costs.travel(seq[1],s.at)
    fee=opt["compute_ms"]/1000.
    if not all(isfinite(v) and v>0 for v in (forward,undo,shutter,fee)):
        return dict(why="invalid-charge")
    # Observed service, outcome and release role. The uncertainty stress
    # inserts one entire adverse layout, not one favorable resampled row.
    grouped=defaultdict(list)
    failed=0
    for q in costs.prior.get("mobile",()):
        if q["role"]!="D" or q["n"]!=s.images or q["block"].endswith("/original"):
            continue
        t=q["duration"]
        if not isfinite(t) or t<=0:
            return dict(why="invalid-history")
        if t<=s.age:
            continue
        if q["status"]=="complete" and q["outcome"] is True:
            delta=min(forward,max(0.,t-s.age-fee))-extra-fee
        elif q["status"] in ("timeout","network_error"):
            failed+=1
            delta=-fee
        else:
            delta=-forward-undo-fee
        grouped[q["block"].split("/")[0]].append(delta)
    if len(grouped)<opt["min_rows"]:
        return dict(why="no-history",layouts=len(grouped))
    worst=-forward-undo-fee
    gains=[mean([mean(v) for k,v in grouped.items() if k!=omit]+[worst])
                for omit in [None]+list(grouped)]
    gross=min(gains)
    risk=opt.get("insert_extra_risk",0.)
    if not isfinite(risk) or not 0<=risk<=1:
        return dict(why="invalid-risk")
    return dict(why="measured",gain_s=gross-risk*s.remaining,adverse=worst,
           layouts=len(grouped),alive=sum(map(len,grouped.values())),failures=failed,
           forward=forward,undo=undo,default=seq,alternative=changed,travel=paths,
           coverage_break_even=max(0.,gross-opt["margin"])/s.remaining,
           additional_travel=extra,extra_risk=risk,
           assumptions="Comparable ID quality and duration. Frozen serial suffix. One additional adverse layout.")


def reconsider(loop,s,previous,prior,task,signal):
    """Use an already released intervening D while the chosen far D is unavailable."""
    from dataclasses import replace
    from .arrival import unobserved
    r=loop.robot
    opt=loop.options
    if (not opt.get("insert_ready") or not r.many_order or opt.get("disable_many_order")
            or opt.get("disable_released_order")
            or loop.method in ("common","without-early") or not prior.on_order or not prior.on_owed
            or prior!=r.intent or prior.order!=s.order or task.done() or loop.recovery_due
            or loop.packet_tail or loop.repair_front or loop.retained or loop.ask_held or loop.held
            or loop.ids.debt or loop.ids.active or not r.fresh() or r.active()!=s.at
            or loop.ledger.facts!=s.facts or loop.ledger.violations or loop.ledger.conflict
            or r.scene["catalog"]["scene_conditions"].get("dynamic") is not False):
        return previous
    initial=perf_counter()
    jobs=opportunity(s)
    def fallback(detail=None):
        dt=previous["compute_s"]+perf_counter()-initial
        result=dict(previous,compute_s=dt)
        if detail:
            result["direct_alternative"]=detail
        if dt>opt["compute_ms"]/1000.:
            result.update(selected="wait",target=None,why="calculation-limit")
        return result
    if (not jobs or jobs[0]!=previous.get("target") or
            any(not r.ledger.permits(k) for k in jobs) or
            any(v["key"]==jobs[1] for v in r.flight.frames.values())):
        return fallback()
    try:
        r.flight.platform.check_goal(r.flight.goals[jobs[0]])
        return fallback()
    except ValueError as exc:
        if not unobserved(exc):
            return fallback()
    except RuntimeError:
        return fallback()
    dest=jobs[1]
    if not r.single_leg(dest) or task.done():
        return fallback()
    now=monotonic()
    state=replace(s,age=now-signal.sent_at,remaining=r.execution_deadline_monotonic-now,
                  motion_left=r.motion_limit-r.flight.motion)
    proof=recovery(state,opt)
    data=dict(from_target=jobs[0],site=dest,proof=proof,why=proof["why"],admission="goal_unobserved",
              at=s.at,remaining=state.remaining,motion_left=state.motion_left,slots=state.sends)
    if not proof["ok"]:
        return fallback(data)
    if loop.policy_method in ("without-history","prefetch") or opt.get("nearest_only"):
        data.update(why="first-intervening")
    elif loop.policy_method=="flexed":
        price=value(state,r.costs,opt)
        data.update(estimate=price,why=price["why"])
        if price["why"]!="measured" or price["gain_s"]<=opt["margin"]:
            return fallback(data)
        data["why"]="measured-intervening"
    else:
        return fallback(data)
    end=previous["compute_s"]+perf_counter()-initial
    if (end>opt["compute_ms"]/1000. or task.done() or r.intent!=prior
            or not r.fresh() or loop.ledger.facts!=s.facts or r.active()!=s.at
            or not r.ledger.permits(dest) or not r.single_leg(dest)):
        return fallback(data)
    elapsed=previous["compute_s"]+perf_counter()-initial
    if elapsed>opt["compute_ms"]/1000.:
        return fallback(data)
    return dict(selected="backtrack",target=dest,why=data["why"],at=s.at,age=state.age,
            pending=s.work(),proof=proof,inserted=data,compute_s=elapsed)


def valid_response(loop,action,reply,early,data,prior):
    r=loop.robot
    ledger=loop.ledger
    if not isinstance(action,dict) or not isinstance(reply,dict) or reply.get("report"):
        return False
    due={v.name for v in ledger.outstanding}
    goal=r.resolve(action.get("goal")) if action.get("type")=="move" else None
    return (r.intent==prior and prior.on_order and prior.on_owed and ledger.offer==prior.order
            and ledger.rows.get(early["at"],{}).get("evidence_image_id")==data["current_image_id"]
            and due==set(early["pending"])-{early["at"]} and early["target"] in due
            and not ledger.conflict and not ledger.violations
            and not set(action)-{"type","goal","immediate"} and action.get("immediate",False) is False
            and (action=={"type":"record"} or goal in due))


def perform(loop,future,choice,data,prior):
    """Mark arrival before attempting the shutter. Don't spend a revoked one."""
    r=loop.robot
    site,origin=choice["target"],choice["at"]
    try:
        r.move(site,single=True)
    except (ValueError,RuntimeError,TimeoutError) as exc:
        if not r.fresh() or r.active()!=origin or not matches(r.snapshot(),r.flight.goals[origin]):
            raise RuntimeError("Unknown pose after failed intervening flight") from exc
        r.log("advance-failed",step=loop.step,error=type(exc).__name__)
        return None
    if r.active()!=site or not r.fresh() or not matches(r.snapshot(),r.flight.goals[site]):
        raise RuntimeError("Unverified intervening position")
    loop.held=None
    r.log("intervening-arrived",step=loop.step,origin=origin,site=site)
    if future.done():
        if future.cancelled() or future.exception() is not None:
            return choice
        result=future.result()
        cmd=result.get("action") if isinstance(result,dict) else None
        if not valid_response(loop,cmd,result,choice,data,prior):
            r.log("intervening-no-photo",step=loop.step,site=site)
            return choice
    if (r.intent!=prior or not r.ledger.permits(site) or r.ledger.conflict
            or r.ledger.violations or not r.fresh()):
        return choice
    try:
        loop.held=r.observe()
    except (ValueError,RuntimeError,TimeoutError) as exc:
        r.log("intervening-shutter-failed",step=loop.step,site=site,error=type(exc).__name__)
    return choice


def receive(loop,future,early,data,prior):
    """Bind the active receipt, or return on revocation, omission or timeout."""
    if not early or not early.get("inserted"):
        return future.result(),early
    r=loop.robot
    origin,site=early["at"],early["target"]
    ledger=loop.ledger
    held=loop.held
    def undo():
        if (not r.fresh() or not ledger.permits(origin) or r.active()!=site):
            raise RuntimeError("Cannot safely return from intervening observation")
        r.log("intervening-return",step=loop.step,origin=origin,site=site)
        loop.held=None
        r.move(origin)
        if r.active()!=origin or not matches(r.snapshot(),r.flight.goals[origin]):
            raise RuntimeError("Original close-up pose is unconfirmed")
        r.log("intervening-restored",step=loop.step,origin=origin,site=site)
    try:
        reply=future.result()
    except Exception:
        undo()
        raise
    action=(reply.get("action") or {}) if isinstance(reply,dict) else {}
    command=action if isinstance(action,dict) else {}
    goal=r.resolve(command.get("goal")) if command.get("type")=="move" else None
    current=ledger.rows.get(origin,{}).get("evidence_image_id")==data["current_image_id"]
    due={v.name for v in ledger.outstanding}
    if (not valid_response(loop,command,reply,early,data,prior) or not held
            or not r.fresh() or r.active()!=site or held[0]["key"]!=site or held[0]["epoch"]!=r.epoch
            or not matches(held[0],r.flight.goals[site]) or not ledger.permits(site)):
        undo()
        if not current and origin not in ledger.facts and not ledger.conflict and not ledger.violations:
            loop.survey_retry=loop.recovery_due=origin
            loop.protected=max(0,loop.protected-1)
        return reply,None
    r.log("intervening-adopt",step=loop.step,origin=origin,site=site,requested=goal,
          exposure=held[0]["exposure"],source=data["current_image_id"],remaining=sorted(due))
    loop.survey_tail=loop.survey_tail.union(due)
    loop.protected=3
    if goal and goal!=site:
        # Preserve the raw model response. The loop will reuse the measured
        # arrival and pass this exposure to the next ordinary observation.
        return dict(reply,action=dict(type="move",goal=site)),early
    return reply,early
