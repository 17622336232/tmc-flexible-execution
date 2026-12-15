"""Resume an explicitly issued, postponed move while the last fronts are judged.

Only motion is allowed here. The next actual reply still controls a
new camera exposure. A changed destination costs a full return first.
"""
from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import mean
from time import monotonic,perf_counter

from .arrival import matches
from .inbound import hops
from .mobile import State,detail,distance,shell


def plain_move(command):
    """Only a plain deferrable move can authorize a speculative approach."""
    return (isinstance(command,dict) and set(command)<={"type","goal","immediate"}
            and command.get("type")=="move" and isinstance(command.get("goal"),str)
            and bool(command["goal"].strip()) and command.get("immediate",False) is False)


def due(state,group,target):
    """Check the public closure of earlier sites, without completing the tail."""
    if (not state.shutter or not 3<=len(state.order)<=6 or not 2<=len(group)<=3
            or state.order!=tuple("S%d"%(i+1) for i in range(len(state.order)))
            or state.at!=state.order[-1] or tuple(group)!=state.order[-len(group):]
            or not target or any(k in state.facts for k in group)):
        return ()
    done=state.order[:-len(group)]
    if any(type(state.facts.get(k)) is not bool for k in done):
        return ()
    released=tuple(detail(k) for k in reversed(done) if state.facts[k])
    if any(k not in released or not isinstance(v,str) or not v.strip()
           for k,v in state.facts.items() if k not in done):
        return ()
    active=tuple(k for k in released if k not in state.facts)
    return active if target in active else ()


def route_limit(origin,goal,order,poses):
    """Count possible intermediate *measured* S poses and the nominal last hop.

    Every earlier S came from a landing within 0.35 m of its goal. A via
    must be over 0.5 m closer to the final target. Even with 0.35 m landing
    error the distance decreases. Every via is removed after one visit.
    Include a prior observation of the target itself, which may be distinct
    from the nominal final pose.
    """
    if origin==goal:
        return 0
    radius=distance(poses[origin],poses[goal])+.35
    eligible=sum(distance(poses[k],poses[goal])-.35+.5<=radius+1.e-8 for k in order)
    return max(hops(origin,goal),1+eligible)


def charge(state,group,target,carry,opt,poses):
    """Preserve the earlier tail, or restore first and honor any new legal D.

    The first leg is explicitly admitted on the current map. Reversal
    may need intervening S stations. Subsequent work is conservatively
    priced without additional service overlap. The extra command-only
    turn and the final independent H confirmation are distinct expenses.
    """
    from .packet_stage import suffix
    owing=due(state,group,target)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    keys=("seconds","motion","sends")
    required=set(state.order)|{detail(k) for k in state.order}
    if (not owing or any(k not in poses or any(not isfinite(poses[k].get(t,float("nan"))) for t in "xyz")
                          for k in required) or not opt.get("reserve_terminal_order") or not carry
            or not carry.get("complete_front_record") or not 0<=state.age<a
            or any(not isfinite(x) or x<=0 for x in
                   (m,p,a,h,c,state.remaining,state.motion_left,state.sends,
                    *(carry.get(k,-1) for k in keys)))):
        return dict(ok=False,why="no-paid-return")
    worst={k:carry[k] for k in keys}
    count=0
    limits={}
    def moves(x,y):
        if (x,y) not in limits:
            limits[x,y]=route_limit(x,y,state.order,poses)
        return limits[x,y]
    for bits in product((False,True),repeat=len(group)):
        owed=owing+tuple(detail(k) for k,v in zip(group,bits) if v)
        for repeat in (None,)+tuple(group):
            for first in (None,)+owed:
                if repeat and first==detail(repeat):
                    continue
                r=suffix(state.order,owed,first,repeat,opt,backups=False,concurrent=False)
                route=r["route"]
                directions=zip([state.at]+route,route)
                additional=sum(moves(x,y)-hops(x,y) for x,y in directions)
                r["seconds"]+=additional*(m+c)
                r["motion"]+=additional*m
                # If the last survey merely records its answers, one
                # additional movement instruction may still be necessary.
                r["seconds"]+=p+a+2*c
                r["sends"]+=1
                for k in keys:
                    worst[k]=max(worst[k],r[k])
                count+=1
    back=moves(target,state.at)
    seconds=max(a-state.age,m+c)+c+back*(m+c)+worst["seconds"]
    motion=(1+back)*m+worst["motion"]
    reason=("time" if seconds>=state.remaining else "flight" if motion>=state.motion_left
            else "slots" if worst["sends"]>state.sends else "funded")
    return dict(ok=reason=="funded",why=reason,seconds=seconds,motion=motion,sends=worst["sends"],
                alternatives=count,rollback_legs=back,tail=worst,previous=list(owing))


def value(s,group,target,costs,opt):
    """Compare waiting with an already requested flight. No pre-read bonus."""
    by=defaultdict(list)
    n=max(4,opt["min_rows"])
    length=distance(costs.goals[s.at],costs.goals[target])
    paired=[r for r in costs.prior.get("confirmed_roundtrips",()) if abs(r["meters"]-length)<=.03]
    if (not isfinite(length) or not 0<length<=opt["leg_span"] or
            len({r["group"] for r in paired})<n or
            any(not v.get("complete") or any(not isfinite(v[k]) or v[k]<=0 for k in ("forward","undo"))
                or v["outward_legs"]!=1 or v["forward"]>opt["move_bound"] or
                v["undo"]>v["inward_legs"]*opt["move_bound"] for v in paired)):
        return dict(why="unsupported-motion")
    legs=[r["forward"] for r in paired]
    fee=opt["compute_ms"]/1000.
    # Pair real outward and reverse times. Inspect multi-hop sensitivity
    # separately and retain the larger geometric proof in either case.
    rejection=-max(r["forward"]+r["undo"] for r in paired)-2*opt["check_bound"]-fee
    back=route_limit(target,s.at,s.order,costs.goals)
    adverse=-max(legs)-opt["check_bound"]-back*(opt["move_bound"]+opt["check_bound"])-fee
    live=direct=same_debt=0
    for r in costs.prior.get("postponed_fronts",()):
        if r["width"]!=len(group):
            continue
        status=r.get("status")
        t=r.get("seconds",0.)
        if (not isfinite(t) or not 0<t<=opt["service_bound"] or
                status not in ("use","restore","timeout","network_error")):
            return dict(why="unsupported-response")
        if t<=s.age:
            continue
        direct+=int(abs(r["meters"]-length)<=.03)
        same_debt+=int(r["owed"]==sum(k.startswith("D") for k in s.work()))
        if not opt.get("transfer_deferred_intent") and abs(r["meters"]-length)>.03:
            continue
        # Charge one dispatch overhead whether hidden by service or not.
        left=min(min(legs),max(0.,t-s.age))
        amount=left-fee if status=="use" else left+rejection if status=="restore" else -fee
        by[r["group"]].append(amount)
        live+=1
    if len(by)<n:
        return dict(why="insufficient-history",groups=len(by),same_distance=direct,same_owed=same_debt)
    # Retain layout correlations. Drop one layout, add a fully adverse
    # one with no overlap and the entire measured reversal charged.
    def stress(extra):
        return min(mean([mean(data) for k,data in by.items() if k!=omit]+[extra])
                   for omit in [None,*by])
    measured=stress(rejection)
    conservative=stress(adverse)
    gain=conservative if opt.get("stress_deferred_undo") else measured
    return dict(why="priced",gain_s=gain,groups=len(by),observations=live,
                measured_s=measured,hard_reverse_s=conservative,rollback_limit=back,
                same_distance=direct,same_owed=same_debt,roundtrips=len(paired),
                motion_groups=len({r["group"] for r in paired}),
                fastest=min(legs),slowest=max(legs),adverse_s=rejection,
                assumption="Matched-width intention transfer only if enabled. Paired historical movements. "
                           "No assumed success for an unobserved target.")


def choice(state,group,target,carry,costs,opt,method):
    bound=charge(state,group,target,carry,opt,costs.goals)
    r=dict(selected="wait",at=state.at,site=target,proof=bound,why=bound["why"],
           fields=tuple(group),age=state.age)
    if not bound["ok"]:
        return r
    if method in ("prefetch","without-history"):
        return dict(r,selected="resume",why="first-legal")
    if method!="flexed":
        return r
    estimate=value(state,group,target,costs,opt)
    if estimate.get("gain_s",0.)>opt["margin"] and not opt.get("return_join_extra_failure",0.):
        return dict(r,selected="resume",why="positive-gain",estimate=estimate)
    return dict(r,why=estimate["why"] if "gain_s" not in estimate else "wait-cheaper",estimate=estimate)


def age(loop,signal,exposure):
    return monotonic()-signal.sent_at


def begin(loop,job,task,signal,facts):
    from .departure import launch,enabled
    if not enabled(loop):
        return False
    r=loop.robot
    ledger=r.ledger
    intent=r.intent
    group=job.groups[job.i]
    goal=getattr(job,"deferred",None)
    here=r.active()
    if (not goal or not loop.options.get("strict_sweep_receipt") or not intent.on_owed
            or not job.variable or not job.valid(loop) or job.plain or job.lost or job.following()
            or len(group)<2 or group[-1]!=here or task.done() or loop.recovery_due
            or loop.method in ("common","without-early","without-transit")
            or any(k not in job.backup or k in facts for k in group)
            or any(v["key"]==goal for v in r.flight.frames.values())
            or ledger.facts!=facts or facts.get(shell(goal)) is not True
            or any(k not in ledger.offer or not distance(v,r.flight.goals[k])<=.35
                   for k,v in getattr(r.flight,"visited",{}).items())
            or not ledger.permits(goal) or goal in facts or not r.single_leg(goal)):
        return False
    t0=perf_counter()
    origin=r.snapshot()
    if not matches(origin,r.flight.goals[here]):
        return False
    delay=age(loop,signal,job.backup[here][0]["exposure"])
    st=State(ledger.offer,facts,here,delay,r.execution_deadline_monotonic-monotonic(),
             loop.model.request_budget.limit-loop.model.calls,len(group)+1,r.motion_limit-r.flight.motion)
    d=choice(st,group,goal,job.proof["tail"],r.costs,loop.options,loop.policy_method)
    elapsed=perf_counter()-t0
    if elapsed>loop.options["compute_ms"]/1000.:
        d.update(why="calculation-limit",selected="wait")
    r.log("deferred-leg-choice",step=loop.step,compute_s=elapsed,**d)
    if (d["selected"]!="resume" or task.done() or r.intent!=intent or not job.valid(loop)
            or ledger.facts!=facts or not ledger.permits(goal) or r.active()!=here
            or loop.model.request_budget.limit-loop.model.calls!=st.sends or not r.single_leg(goal)):
        return True
    moved,arrival=launch(loop,task,lambda:r.move(goal,single=True),proof=d["proof"],
                         event="advance",step=loop.step,origin=here,site=goal,
                         selected="resume",sent=signal.sent_at)
    if not moved:
        return True
    if (not r.fresh() or r.active()!=goal or not matches(arrival,r.flight.goals[goal])):
        raise RuntimeError("Lost the admitted close-up position")
    job.direct_leg=(here,goal,origin,arrival,dict(facts))
    r.log("deferred-leg-arrived",step=loop.step,origin=here,site=goal)
    return True


def settle(loop,job,reply,data,prior):
    """Require fresh agreement and a complete, evidenced packet. Never read here."""
    from .packet_stage import grounded_tail
    here,goal,origin,arrival,facts=job.direct_leg
    r=loop.robot
    ledger=r.ledger
    command=reply.get("action") if isinstance(reply,dict) else None
    accepted=grounded_tail(data.get("pending_surveys"),job.groups[job.i],ledger,facts,True)
    if not (r.fresh() and r.active()==goal and matches(r.snapshot(),r.flight.goals[goal])):
        raise RuntimeError("Cannot settle from an unconfirmed pose")
    if (accepted and job.valid(loop) and r.intent==prior and ledger.permits(goal)
            and goal not in ledger.facts and plain_move(command) and not reply.get("report")
            and r.resolve(command["goal"])==goal):
        job.direct_feedback=dict(ok=True,position=arrival["position"],yaw=arrival["yaw"])
        r.log("deferred-leg-used",step=loop.step,site=goal,fields=accepted,
              due=[v.name for v in ledger.outstanding])
    else:
        # Restore even on a missing field, a change in intent or a timeout.
        # The original agent retains authority over the next real action.
        r.move(here)
        if not r.fresh() or r.active()!=here or not matches(r.snapshot(),dict(origin["position"],yaw=origin["yaw"])):
            raise RuntimeError("Could not restore the last survey position")
        r.log("deferred-leg-undone",step=loop.step,site=goal,origin=here)
    job.direct_leg=None
