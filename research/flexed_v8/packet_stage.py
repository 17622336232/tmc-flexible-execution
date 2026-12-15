"""A single, reversible approach while the final requested fields are pending.

The earlier GPT move was already released and explicitly postponed. A
via-point is a measured survey pose on its permitted ordinary approach.
No new cabinet is entered, photographed or read on this provisional leg.
"""
from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import mean
from time import monotonic,perf_counter

from .arrival import first_observed,matches
from .inbound import hops
from .mobile import detail,State


def scope(s,target,via):
    if (not s.shutter or not s.order or len(s.order)!=6 or
            s.order!=tuple("S"+str(i) for i in range(1,7)) or s.at!=s.order[-1]
            or any(type(s.facts.get(k)) is not bool for k in s.order[:3])
            or any(k in s.facts for k in s.order[-3:])
            or any(not isfinite(t) or t<0 for t in (s.remaining,s.motion_left,s.sends,s.age))):
        return None
    paid=[detail(k) for k in reversed(s.order[:3]) if s.facts[k]]
    if (set(s.facts)-set(s.order)-set(paid) or any(k in s.facts and
            (not isinstance(s.facts[k],str) or not s.facts[k].strip()) for k in paid)):
        return None
    owing=tuple(k for k in paid if k not in s.facts)
    if (not owing or target!=owing[0] or not via or via not in s.order
            or not int(target[1:])<=int(via[1:])<int(s.at[1:])):
        return None
    return dict(known=len(paid),outstanding=len(owing),owed=owing)


def suffix(order,due,first,revisit,opt,*,backups=True,concurrent=True):
    """Pay the first granted D instruction, then one causal return witness.

    The location with two consecutive omissions after use of a spare is
    physically revisited. The position precedes its dependent D even if it
    will be judged negative. No location is chosen by that unseen outcome.
    """
    route=[] if first is None else [first]
    for k in reversed(order):
        if k==revisit:
            route.append(k)
        if detail(k) in due and detail(k)!=first:
            route.append(detail(k))
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    # One repeat is already included as a physical visit. Only the
    # previously unissued actual S spare receives a shutter credit.
    more=3-int(bool(revisit))
    seconds=more*(p+a+2*c)+h+p+a+2*c
    if revisit and backups:
        seconds-=p+c
    at=order[-1]
    motion=h
    overlap=[]
    for i,k in enumerate(route):
        n=hops(at,k)
        motion+=n*m
        body=n*(m+c)+p
        # Do not count on overlap out of an arbitrary first choice. On
        # subsequent adjacent D departures, reserve up to three independent
        # retained exposures first. No D may overlap its own prerequisite.
        if (concurrent and i>=2 and at.startswith("D") and n<=2 and
                abs(int(at[1:])-int(k[1:]))<=1 and 3*(p+c)+body<=a):
            overlap.append([at,k])
            body=0.
        seconds+=body+a+c
        at=k
    return dict(seconds=seconds,motion=motion,sends=len(route)+more+1,route=route,
                unpaid=revisit,overlap=overlap)


def capacity(s,target,via,opt,carry,*,backups=True,concurrent=True):
    """Keep the previous complete tail AND a fallback for each legal first ID.

    At most three omitted fields, clocks within declared bounds, a static
    epoch, admissible local transfers, and availability of the recourse
    actions. A fresh mission or arbitrary further commands invalidate this
    witness. No prior chance of a positive can remove any branch.
    """
    tag=scope(s,target,via)
    if (not tag or any(not isfinite(opt[k+"_bound"]) or opt[k+"_bound"]<=0
                       for k in ("service","move","photo","check","home"))
            or s.age>=opt["service_bound"] or not carry or any(not isfinite(carry.get(k,-1))
           or carry[k]<=0 for k in ("seconds","motion","sends"))):
        return dict(ok=False,why="invalid-capacity")
    m,a,c=(opt[k+"_bound"] for k in ("move","service","check"))
    first=max(a-s.age,m+c)+c
    restore=hops(via,s.at)
    limits=dict(seconds=carry["seconds"],motion=carry["motion"],sends=carry["sends"])
    expensive={}
    cases=0
    pending=s.order[-3:]
    for flags in product((False,True),repeat=len(pending)):
        due=tag["owed"]+tuple(detail(k) for k,bit in zip(pending,flags) if bit)
        for missing in (None,)+pending:
            for start in (None,)+due:
                # Two omissions cannot simultaneously authorize the same D.
                if missing and start==detail(missing):
                    continue
                r=suffix(s.order,due,start,missing,opt,backups=backups,concurrent=concurrent)
                cases+=1
                for key in limits:
                    if r[key]>limits[key]:
                        limits[key]=r[key]
                        expensive[key]=r
    # Even after a fully restored negative, retain the original contract.
    time=first+restore*(m+c)+limits["seconds"]
    flight=(1+restore)*m+limits["motion"]
    slots=limits["sends"]
    why=("requests" if s.sends<slots else "motion" if s.motion_left<=flight else
         "time" if s.remaining<=time else "covered")
    return dict(ok=why=="covered",why=why,seconds=time,motion=flight,sends=slots,
                restore=restore,tail=limits,limiting=expensive,alternatives=cases)


def benefit(tag,history,age,forward,undo,opt,*,marginal=False):
    """Use archived events with layout weighting, never the open result.

    The action always runs until the first physical boundary. Charge its
    actual unhidden portion plus a complete reverse on rejection. Test
    the most adverse supported remaining service time and one additional
    entirely adverse layout. Single reads support only the branch pattern,
    never the duration of a three-image question.
    """
    if not tag or not all(isfinite(v) and v>0 for v in (forward,undo)) or not isfinite(age) or age<0:
        return dict(why="unpriced")
    samples=history.get("terminal_triples",())
    if any(not q.get("ok") or not isfinite(q["duration"]) or q["duration"]<=0 for q in samples):
        return dict(why="quality")
    # Last component within this service interval. Use only support still alive.
    alive=[q for q in samples if q["duration"]>age]
    if len({q["group"] for q in alive})<opt["min_rows"]:
        return dict(why="clock-support")
    by=defaultdict(list)
    rows=history.get("open_packets",())
    fee=opt["compute_ms"]/1000.
    credit=min(forward,max(0.,min(q["duration"] for q in alive)-age-fee))
    pos=credit-fee
    neg=credit-forward-undo-fee
    actual=adjacent=0
    for q in rows:
        if not marginal and any(q[k]!=tag[k] for k in ("known","outstanding")):
            continue
        if q["status"] not in ("use","restore","timeout","network_error"):
            return dict(why="unknown-prior")
        actual+=int(q["mode"]=="triple")
        adjacent+=int(q["pressed"])
        x=pos if q["status"]=="use" else neg if q["status"]=="restore" else -fee
        by[q["group"]].append(x)
    if len(by)<3 or sum(map(len,by.values()))<opt["min_rows"] or not actual or not adjacent:
        return dict(why="insufficient-transfer-support",layouts=len(by))
    # A held-out and an additional adverse outcome are different: only the
    # latter is allowed to replace the whole pending service with no credit.
    worst=-forward-undo-fee
    estimates=[]
    for omit in [None]+list(by):
        vals=[mean(v) for g,v in by.items() if g!=omit]
        estimates.append(mean(vals+[worst]))
    gain=min(estimates)
    return dict(why="measured",gain=gain,layouts=len(by),available=len(alive),
                modeled_success=pos,modeled_reverse=neg,full_reverse=worst,exact_format=actual,
                explicit_proposals=adjacent,assumption="Common physical admission and service risk")


def selection(s,target,via,costs,opt,carry,mode,**guard):
    tick=perf_counter()
    tag=scope(s,target,via)
    proof=capacity(s,target,via,opt,carry,**guard)
    d=dict(selected="wait",at=s.at,target=target,via=via,context=tag,proof=proof,age=s.age,why=proof["why"])
    if proof["ok"] and mode in ("without-history","prefetch"):
        d.update(selected="stage",why="first-legal")
    elif proof["ok"] and mode=="flexed":
        forward=costs.travel(s.at,via)
        undo=costs.travel(via,s.at)
        if opt.get("rejoin_on_reply"):
            from .return_join import benefit as evaluate
            estimate=evaluate(s,via,costs.prior,opt)
        else:
            estimate=benefit(tag,costs.prior,s.age,forward,undo,opt,marginal=opt.get("pool_packet_state",False))
        d.update(estimate=estimate,forward=forward,undo=undo,why=estimate["why"])
        if estimate["why"]=="measured":
            if estimate["gain"]>opt["margin"] and (not opt.get("rejoin_on_reply") or not opt.get("return_join_extra_failure",0.)):
                d.update(selected="stage",why="positive-net")
            else:
                d.update(why="preserve")
    d["compute_s"]=perf_counter()-tick
    if d["compute_s"]>opt["compute_ms"]/1000.:
        d.update(selected="wait",why="calculation-limit")
    return d


def bound_results(row,group,ledger):
    """Require a bijection between this send, its receipts and its obligation."""
    if (not isinstance(row,(list,tuple)) or len(row)!=len(group) or
            any(not isinstance(v,dict) or not isinstance(v.get("image_id"),str)
                or not v["image_id"] or v.get("station")!=k
                for v,k in zip(row,group))):
        return {}
    ids={v["station"]:v["image_id"] for v in row}
    if (len(ids)!=len(group) or len(set(ids.values()))!=len(ids) or
            any(type(ledger.facts.get(k)) is not bool or
                ledger.rows.get(k,{}).get("evidence_image_id")!=name
                for k,name in ids.items())):
        return {}
    return ids


def complete_negative(row,group,ledger):
    names=bound_results(row,group,ledger)
    return names if not any(ledger.facts[k] for k in names) else {}


def grounded_tail(row,group,ledger,prior,allow_positive):
    """Do not retire a newly released inspection when retaining the same leg."""
    valid=bound_results(row,group,ledger)
    if (not valid or not prior or set(prior).intersection(group)
            or ledger.conflict or ledger.violations
            or ledger.facts!={**prior,**{k:ledger.facts[k] for k in valid}}):
        return {}
    released={detail(k) for k in valid if ledger.facts[k]}
    if released and not allow_positive:
        return {}
    due={detail(k) for k in ledger.offer if prior.get(k) is True and detail(k) not in prior}
    if not due or {x.name for x in ledger.outstanding}!=due|released:
        return {}
    return valid


def preserve_reverse(state):
    """After an undo, never divert the first off-route D or an open front.

    Only the descending *available* sequence can exploit the reserved
    adjacent overlap. A pending repeated front always precedes its D.
    """
    if not state.at.startswith("D"):
        return True
    for k in reversed(state.order):
        if k not in state.facts:
            return True
        if state.facts[k] is True and detail(k) not in state.facts:
            return detail(k)!=state.at
    return True


def start(loop,job,task,signal,facts):
    """Only the same first measured waypoint of the actual postponed move."""
    if loop.options.get("resume_deferred_leg"):
        from .deferred_leg import begin
        if begin(loop,job,task,signal,facts):
            return
    r=loop.robot
    flight=r.flight
    target=getattr(job,"deferred",None)
    at=r.active()
    group=job.groups[job.i]
    if (not target or len(group)!=3 or group[-1]!=at or job.lost or job.following()
            or not job.variable or not job.valid(loop) or job.plain or loop.recovery_due or task.done()
            or loop.method in ("common","without-early","without-transit")
            or not r.ledger.permits(target) or target in facts or r.ledger.facts!=facts
            or any(k not in job.backup or k in facts for k in group)
            or any(v["key"]==target for v in flight.frames.values())):
        return
    tick=perf_counter()
    origin=r.snapshot()
    if not matches(origin,flight.goals[at]):
        return
    try:
        hit=first_observed(origin["position"],flight.goals[target],flight.visited,flight.platform.check_goal)
    except (ValueError,RuntimeError):
        return
    if not hit or task.done():
        return
    via,waypoint=hit
    now=monotonic()
    s=State(r.ledger.offer,facts,at,now-signal.sent_at,r.execution_deadline_monotonic-now,
            loop.model.request_budget.limit-loop.model.calls,4,r.motion_limit-flight.motion)
    # Capture permissions at the decision point, before using any
    # command from the outstanding request. Later changes are rechecked.
    opt=dict(loop.options,order_at_dispatch=bool(r.intent.on_order))
    decision=selection(s,target,via,r.costs,opt,job.proof["tail"],loop.policy_method,
            backups=not loop.options.get("disable_packet_spare_credit",False),
            concurrent=not loop.options.get("disable_packet_overlap_credit",False))
    decision.update(left_s=s.remaining,left_motion=s.motion_left,left_sends=s.sends,
            exposures={k:job.backup[k][0]["exposure"] for k in group})
    decision["compute_s"]=perf_counter()-tick
    if decision["compute_s"]>loop.options["compute_ms"]/1000.:
        decision.update(selected="wait",why="calculation-limit")
    r.log("packet-stage-choice",step=loop.step,sent=signal.sent_at,**decision)
    proof=decision["proof"]
    if (decision["selected"]!="stage" or task.done() or not job.valid(loop)
            or r.active()!=at or r.ledger.facts!=facts or r.ledger.offer!=s.order
            or not r.ledger.permits(target) or flight.visited.get(via)!=waypoint
            or loop.model.request_budget.limit-loop.model.calls!=s.sends
            or r.execution_deadline_monotonic-monotonic()<=proof["seconds"]
            or r.motion_limit-flight.motion<=proof["motion"] or task.done()):
        return
    move=dict(step=loop.step,at=at,target=target,via=via)
    r.log("packet-stage-start",**move)
    if task.done():
        r.log("packet-stage-cancel",**move)
        return
    begin=monotonic()
    from .departure import launch
    if not launch(loop,task,lambda:flight.move(via,single=True,waypoint=waypoint),proof=proof)[0]:
        r.log("packet-stage-cancel",**move)
        return
    r.costs.update(at,via,monotonic()-begin)
    if not r.fresh() or r.active()!=via or not matches(r.snapshot(),waypoint):
        raise RuntimeError("Unconfirmed provisional position")
    job.provisional=move,origin,dict(facts)
    job.provisional_proof=proof
    r.log("packet-stage-landed",**move)


def settlement(loop,job,reply,data,before):
    """Return to the captured pose even after cancellation or interrupted service."""
    candidate=getattr(job,"provisional",None)
    if not candidate:
        return
    move,origin,prior=candidate
    r=loop.robot
    ledger=r.ledger
    action=(reply.get("action") or {}) if isinstance(reply,dict) else {}
    command=action if isinstance(action,dict) else {}
    requested=r.resolve(command.get("goal")) if command.get("type")=="move" else None
    row=data.get("pending_surveys",())
    rejoin=loop.options.get("rejoin_on_reply",False)
    names=grounded_tail(row,job.groups[job.i],ledger,prior,
                        loop.options.get("same_owed_goal",False) or rejoin)
    here=move["at"]
    target=move["target"]
    if (not r.fresh() or r.active()!=move["via"] or not ledger.permits(here)
            or not matches(r.snapshot(),r.flight.goals[move["via"]])):
        raise RuntimeError("Cannot verify transfer before settlement")
    grounded=bool(names)
    ordinary=(isinstance(reply,dict) and not reply.get("report")
              and set(command)<= {"type","goal","immediate"} and command.get("immediate",False) is False)
    valid=(grounded and ordinary and job.valid(loop) and r.intent==before and requested==target
        and target not in ledger.facts and ledger.permits(target))
    if valid:
        if loop.options.get("price_future_order"):
            from .landed_order import apply
            if apply(loop,job,reply,before,move,names):
                return
        job.provisional=None
        added=[detail(k) for k in names if ledger.facts[k]]
        if added:
            loop.packet_tail=ledger.offer
        r.log("packet-stage-continued",**move,sources=names,added=added,
              owed=[x.name for x in ledger.outstanding])
        return
    if (rejoin and grounded and ordinary and requested!=target and r.intent==before
            and job.valid(loop) and not loop.options.get("disable_redirection")):
        from .return_join import redirect,perform
        tick=perf_counter()
        supported=redirect(loop,job,here,move["via"],requested,names,command)
        seconds=perf_counter()-tick
        r.log("return-join-check",**move,requested=requested,eligible=supported,compute_s=seconds)
        if (supported and seconds<=loop.options["compute_ms"]/1000. and r.intent==before
                and r.active()==move["via"] and job.valid(loop) and r.ledger.permits(requested)):
            began=monotonic()
            feedback=perform(loop,job,move["via"],requested,before)
            if feedback:
                job.direct_feedback=feedback
                job.provisional=None
                loop.packet_tail=ledger.offer
                r.log("packet-stage-redirect",**move,requested=requested,sources=names,began=began,
                      added=[detail(k) for k in names if ledger.facts[k]],owed=[x.name for x in ledger.outstanding])
                return
    # Clearance of the new target, the scope and the old defer grant can
    # all be revoked without preventing the physical undo.
    r.log("packet-stage-return",**move,grounded=grounded)
    r.move(here)
    if (not r.fresh() or r.active()!=here or not matches(r.snapshot(),r.flight.goals[here])
            or not matches(r.snapshot(),dict(origin["position"],yaw=origin["yaw"]))):
        raise RuntimeError("Failed to restore survey pose")
    job.provisional=None
    r.log("packet-stage-restored",**move)
    # If the response requests a legal first close-up, let the normal
    # actuator carry it out. Retain the REAL supplemental images so they
    # can be presented after arrival before the current ID is requested.
    missing=[k for k in job.groups[job.i] if k not in ledger.facts]
    if ordinary and job.valid(loop) and r.intent==before:
        loop.packet_tail=ledger.offer
    if (ordinary and missing and len(missing)<=3 and job.valid(loop) and r.intent==before and requested and
            requested.startswith("D") and ledger.permits(requested) and requested not in ledger.facts
            and not reply.get("report") and all(k in job.backup for k in missing)):
        loop.packet_repairs=(requested,[job.backup[k] for k in missing],ledger.offer)
        r.log("packet-stage-held",**move,first=requested,missing=missing)


def offer_spares(loop):
    """Consume no spare as the current view of a different physical station."""
    goal,kept,order=loop.packet_repairs
    loop.packet_repairs=None
    r=loop.robot
    if (not r.fresh() or not r.ledger.permits(goal) or r.ledger.offer!=order or not r.intent.on_owed
            or r.ledger.conflict or r.ledger.violations or r.active()!=goal
            or not matches(r.snapshot(),r.flight.goals[goal]) or loop.held or loop.front_repairs):
        r.log("packet-repair-not-offered",step=loop.step,goal=goal)
        return
    loop.held=r.observe()
    from .sweep_runtime import queue_repairs
    queue_repairs(loop,kept)
    loop.repair_at=goal
    r.log("packet-repair-ready",step=loop.step+1,goal=goal,
             spares=[obs["exposure"] for obs,_ in kept],current=loop.held[0]["exposure"])
