"""One confirmed return instruction and one unresolved batch of fronts.

A grant to defer does not authorize a speculative close-up. The only
provisional action goes to a previously *visited front*. A different D
requires its own bound positive and an explicit, current move command.
"""
from collections import defaultdict
from math import isfinite
from statistics import mean
from time import monotonic

from .arrival import matches
from .inbound import hops
from .mobile import detail,shell


def clock(x,y,h,*,symmetric=False):
    """Observed extremes, never a map admission or a skill guarantee."""
    routes=h.get("release_routes",{}).get("6",{})
    keys=[x+">"+y]+([y+">"+x] if symmetric else [])
    rows=[routes[k] for k in keys if k in routes]
    if (not rows or any(r.get("failed") or not r.get("groups") or
              not isfinite(r["max"]) or not 0<r["min"]<=r["max"] for r in rows)):
        return None
    return min(r["min"] for r in rows),max(r["max"] for r in rows)


def benefit(state,via,h,opt):
    """Conservative price until rejoining the original downstream instruction.

    Use the same layout to pair its real response class and remaining time.
    For a new command allow only a measured, direct D path. If the action
    or the route isn't supported, include physical rollback. Model one
    extra adverse layout with no waiting credit, on every layout deletion.
    """
    rows=h.get("return_instructions",())
    if not rows:
        return dict(why="no-tail-receipts")
    origin=state.at
    leg=clock(origin,via,h,symmetric=True)
    age=state.age
    fee=opt["compute_ms"]/1000.
    margin=opt.get("check_bound",0.)
    risk=opt.get("return_join_extra_failure",0.)
    shared=h.get("entry_outage",0.)
    if (not leg or any(not isfinite(x) or x<0 for x in (age,fee,margin,risk,shared))
            or max(risk,shared)>1 or leg[1]+margin>opt["move_bound"]):
        return dict(why="missing-flight")
    flight_low,flight_high=leg[0],leg[1]+margin
    undo=flight_high
    paired=defaultdict(list)
    plain=defaultdict(list)
    factual=defaultdict(list)
    lost=live=switched=0
    uncertain=[]
    # The comparator at the original pose can itself change the visit
    # order. Its later movements cannot be cancelled as a shared suffix
    # merely because the first raw text command is unchanged.
    order_sensitive=bool(opt.get("price_future_order") and opt.get("order_at_dispatch")
                         and opt.get("released_order") and not opt.get("disable_released_order"))
    original_debt=[k for k in state.work() if k.startswith("D")]
    for e in rows:
        if (e.get("source")!="mobile" or not e.get("prior_command") or
                e.get("prior_command") not in {detail(k) for k in state.order[:3]}
                or e.get("first_released",e["prior_command"])!=e["prior_command"]):
            return dict(why="unverified-postponement")
        duration=e["duration"]
        role=e["branch"]
        if (not isfinite(duration) or not 0<duration<=opt["service_bound"] or not e["group"]
                or role not in ("same","changed","undo","interrupted")):
            return dict(why="invalid-history")
        if duration<=age:
            continue
        live+=int(e["source"]=="mobile")
        # Cost the entire leg if interrupted. This may overcharge a
        # dropped request. It never credits mission recovery from a timeout.
        left=max(0.,duration-age-fee)
        spill=max(0.,flight_high-left)
        gain=old=-spill-undo-fee
        if role=="same":
            gain=old=min(flight_low,left)-fee
        elif role=="changed":
            target=e.get("target")
            if target not in {detail(k) for k in state.order[-3:]}:
                return dict(why="invalid-target")
            new=clock(via,target,h)
            original=clock(origin,target,h)
            if (not opt.get("disable_redirection") and new and original
                    and new[1]+margin<=opt["move_bound"]):
                gain=original[0]-new[1]-margin-spill-fee
                switched+=1
        elif role=="interrupted":
            lost+=1
            gain=old=-flight_high-undo-fee
        if order_sensitive and role in ("same","changed"):
            count=e.get("triggered")
            # The survey is monotone, with all confirmations in the
            # far half closer to the original terminal pose than any old
            # item. For two releases a suggested nearest first cannot be
            # displaced there. More than two may use a different rule.
            coupled=(type(count) is not int or not 0<=count<=3
                     or not original_debt or count+len(original_debt)>2
                     or (role=="same" and count!=0)
                     or (role=="changed" and count!=1))
            if opt.get("uniform_pair_policy") and count is not None and type(count) is int:
                # Unlike the earlier nearest-only candidate generator,
                # either visit can now be proposed after the receipt.
                coupled=coupled or len(original_debt)+count>=2
            if coupled:
                # V8 unknown suffix: the alternative may cost the entire
                # remaining horizon. Do not price it as a local undo or
                # transfer an additional success from sparse nominal data.
                uncertain.append(dict(group=e["group"],raw=role,additional=count))
                gain=old=-state.remaining
        paired[e["group"]].append(gain)
        plain[e["group"]].append(old)
        factual[e["group"]].append(role)
    minimum=max(4,opt["min_rows"])
    if uncertain:
        return dict(why="unpriced-future-order",layouts=len(paired),mobile=live,
              uncertain=uncertain,lower_gain=-state.remaining,risk_upper=1.,
              note="Same text need not imply the same executable first visit.")
    if len(paired)<minimum or live<2:
        return dict(why="insufficient-layouts",layouts=len(paired),mobile=live)
    extra=-flight_high-undo-fee
    def stress(pool):
        costs={k:mean(v) for k,v in pool.items()}
        values=[mean([t for label,t in costs.items() if label!=omitted]+[extra])
                for omitted in [None]+sorted(costs)]
        v=min(values)
        return v-max(0.,v)*shared-risk*state.remaining
    return dict(why="measured",gain=stress(paired),always_restore_on_change=stress(plain),
            unsupported_interruption=lost,layouts=len(paired),mobile=live,
            waited_s=age,forward=[flight_low,flight_high],rollback_s=undo,
            timed_changes=switched,extra_layout_s=extra,classes=dict(factual),
            roles={k:mean(v) for k,v in paired.items()},
            note="Same first-return role, stable static map and identical subsequent service. "
                 "Unmeasured alternative directions receive no shortcut credit.")


def redirect(loop,job,origin,via,goal,grounded,action):
    """Decide *after* return. Changes to earlier instructions stay with GPT.

    The provisional leg already has capacity for rollback to the earlier
    pose and any legal first D. A single admitted direct flight substitutes
    for the first segment of that same suffix. It cannot consume a reserved
    substitute photograph, alter subsequent obligations, or add a question.
    """
    r=loop.robot
    l=r.ledger
    cert=getattr(job,"provisional_proof",None)
    if (not cert or not cert.get("ok") or not grounded or goal is None
            or action.get("type")!="move" or action.get("immediate",False) is not False
            or r.resolve(action.get("goal"))!=goal
            or set(action)-{"type","goal","immediate"}
            or goal not in {detail(k) for k in grounded} or not l.permits(goal)
            or goal in l.facts or goal not in {x.name for x in l.outstanding}
            or any(v.name.startswith("S") for v in l.outstanding)
            or l.conflict or l.violations or not r.fresh() or r.active()!=via
            or not job.valid(loop) or not r.intent.on_owed
            or r.scene["catalog"]["scene_conditions"].get("dynamic") is not False
            or not matches(r.snapshot(),r.flight.goals[via])
            or shell(goal) not in l.released or l.released[shell(goal)]>monotonic()
            or any(x["key"]==goal for x in r.flight.frames.values())
            or loop.recovery_due or loop.front_repairs or loop.held):
        return False
    # Preserve an explicit current goal only at a confirmed single leg.
    # The current pose is never claimed as the original S or an ID view.
    budget=cert["tail"]
    def room():
        return (r.fresh() and r.active()==via and r.ledger.permits(goal)
           and r.execution_deadline_monotonic-monotonic()>budget["seconds"]
           and r.motion_limit-r.flight.motion>budget["motion"]
           and loop.model.request_budget.limit-loop.model.calls>=budget["sends"])
    if not room() or hops(origin,goal)<1 or not r.single_leg(goal) or not room():
        return False
    return bool(l.rows[shell(goal)]["evidence_image_id"]==grounded[shell(goal)]
                and not l.conflict and not l.violations and job.valid(loop))


def perform(loop,job,via,goal,grant,*,admission=None):
    """Commit the admitted single hop. Do not fall through to an implicit detour."""
    from .arrival import unobserved
    r=loop.robot
    f=r.flight
    l=r.ledger
    original=dict(l.facts)
    paid=f.motion
    def ready():
        return (r.active()==via and matches(r.snapshot(),f.goals[via]) and
            r.fresh() and r.intent==grant and job.valid(loop) and l.facts==original
            and not l.conflict and not l.violations and l.permits(goal))
    if (not ready() or not r.single_leg(goal) or not ready()
            or admission is not None and not admission()):
        return None
    try:
        current=r.move(goal,single=True)
    except ValueError as error:
        if not unobserved(error) or paid!=f.motion or not ready():
            raise RuntimeError("Unverified state after denied direct movement") from error
        return None
    if (r.active()!=goal or r.intent!=grant or not matches(current,f.goals[goal])
            or not r.fresh() or l.facts!=original or not l.permits(goal) or not job.valid(loop)):
        raise RuntimeError("Unconfirmed direct continuation")
    return dict(ok=True,position=current["position"],yaw=current["yaw"])
def renew(s,target,opt,repairs):
    """From an in-flight ID, protect every remaining order, even after undo.

    No front result may still be pending. A changed or missed response
    can require reversal from the next D and a fresh camera here. A
    partial adjacent movement can only be at the matching visited S.
    No credit for a retained image or for any future overlap.
    """
    from itertools import permutations
    owed=s.work()
    if (not s.shutter or s.at not in owed or target not in owed or s.at==target
            or not 2<=len(owed)<=6 or len(s.order)!=6 or len(set(s.order))!=6
            or set(s.order)!={"S"+str(i) for i in range(1,7)}
            or type(repairs) is not int or not 0<=repairs<=3
            or any(type(s.facts.get(k)) is not bool for k in s.order)
            or any(k not in s.order and (k not in {detail(j) for j in s.order if s.facts[j]}
                 or not isinstance(v,str) or not v.strip()) for k,v in s.facts.items())
            or any(not isfinite(v) or v<0 for v in (s.age,s.sends,s.motion_left,s.remaining))):
        return dict(ok=False,why="not-settled")
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if not all(isfinite(v) and v>0 for v in (m,p,a,h,c)) or s.age>=a:
        return dict(ok=False,why="outside-clock")
    # All earlier packet fields are already grounded. Work after this
    # dispatch includes every other ID, all remaining retries, and H/report.
    other=[k for k in owed if k!=s.at]
    start=hops(s.at,target)
    reverse=hops(target,s.at)
    def cost(at,seq):
        return sum(hops(x,y) for x,y in zip((at,)+seq,seq))
    adverse=0
    count=0
    for seq in permutations(other):
        count+=1
        adverse=max(adverse,reverse+cost(s.at,seq),cost(target,seq))
    sends=len(other)+repairs+1
    flight=(start+adverse)*m+h
    elapsed=max(a-s.age,start*(m+c)+p+c)+c+adverse*(m+c)+sends*(a+p+2*c)+h+2*c
    reason=("requests" if sends>s.sends else "motion" if flight>=s.motion_left else
            "time" if elapsed>=s.remaining else "covered")
    return dict(ok=reason=="covered",why=reason,motion=flight,seconds=elapsed,sends=sends,
         orders=count,advance=start,later_legs=adverse,repairs=repairs)


def protected_choice(state,choice,options,repairs):
    """Preserve the old reverse suffix unless a replacement is actually affordable."""
    from time import perf_counter
    denied=dict(choice,selected="wait",why="preserve-return-witness",target=None)
    if (not options.get("rejoin_on_reply") or not options.get("renew_return_budget")
            or choice["selected"]=="wait" or not choice.get("proof",{}).get("ok")):
        return denied
    began=perf_counter()
    extra=renew(state,choice.get("target"),options,repairs)
    clock=choice["compute_s"]+perf_counter()-began
    if not extra["ok"] or clock>options["compute_ms"]/1000.:
        return dict(denied,compute_s=clock,renewal=extra)
    proof=dict(choice["proof"])
    for k in ("seconds","motion","sends"):
        proof[k]=max(extra[k],proof.get(k) or 0)
    if (proof["seconds"]+clock>=state.remaining or proof["motion"]>=state.motion_left
            or proof["sends"]>state.sends):
        return dict(denied,compute_s=clock,renewal=extra)
    return dict(choice,proof=proof,compute_s=clock,renewal=extra)
