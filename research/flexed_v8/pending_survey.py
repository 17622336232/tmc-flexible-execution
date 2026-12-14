"""An earlier outstanding ID and one current, unanswered front.

Begin one flight the ordinary platform can already make. Never acquire
the new ID during this response. An incompatible answer first restores
the old observation pose before ordinary controller processing resumes.
"""
from collections import defaultdict
from itertools import permutations
from math import isfinite
from statistics import mean
from time import monotonic,perf_counter

from .arrival import first_observed
from .inbound import hops
from .mobile import detail


def context(s):
    if (not s.shutter or not s.at.startswith("S") or s.at not in s.order
            or len(s.order)!=len(set(s.order)) or not 2<=len(s.order)<=6
            or any(len(k)<2 or k[0]!="S" or not k[1:].isdigit() for k in s.order)
            or any(abs(int(a[1:])-int(b[1:]))!=1 for a,b in zip(s.order,s.order[1:]))
            or set(s.order)!={"S"+str(i+1) for i in range(len(s.order))}
            or [k for k in s.order if k not in s.facts]!=[s.at] or s.at!=s.order[-1]
            or any(type(s.facts[k]) is not bool for k in s.order[:-1])):
        return None
    permitted=[detail(k) for k in reversed(s.order[:-1]) if s.facts[k]]
    missing=[k for k in permitted if k not in s.facts]
    if (not missing or set(s.facts)-set(s.order)-set(permitted)
            or any(not isinstance(s.facts[k],str) or not s.facts[k].strip() for k in permitted if k in s.facts)):
        return None
    return dict(count=len(s.order),known_positive=len(permitted),outstanding=len(missing),n=s.images)


def capacity(s,target,via,opt):
    """Charge current response, restoration, all possible IDs, retry and H.

    Claims are conditional on the same admitted service legs as the common
    controller. A single repeat means a fresh exposure before leaving the
    required pose. This turn does not create a multi-field requirement.
    """
    tag=context(s)
    m,p,a,h,c=[opt[k+"_bound"] for k in ("move","photo","service","home","check")]
    if (not tag or not target or s.work()[1]!=target or s.age>=a
            or any(not isfinite(x) or x<0 for x in (s.age,s.remaining,s.motion_left,s.sends))
            or via!=target and (via not in s.order
            or via==s.at or not min(int(s.at[1:]),int(target[1:]))<=int(via[1:])<=max(int(s.at[1:]),int(target[1:])))):
        return dict(ok=False,why="not-ready")
    elapsed=max(a-s.age,m+c)+c
    branches={}
    for key,restore,positive in (("continue",False,False),("return-negative",True,False),
                                 ("return-positive",True,True)):
        # A current retry, if needed, is stationary until its result is
        # accepted. Only then may the current cabinet enter the list.
        # A normal reply may choose a different order among authorized
        # IDs. Reservation cannot assume the controller picks our cheapest
        # tour. Enumerate every permutation of the outstanding visits
        # (at most six), fixing only an actually agreed first destination.
        fixed=[via,s.at] if restore else [via,target]
        rest=([detail(s.at)] if positive else [])+s.work()[1 if restore else 2:]
        def travel(order):
            route=fixed+list(order)
            return sum(hops(x,y) for x,y in zip(route,route[1:]))
        legs,worst=max((travel(order),order) for order in permutations(rest))
        ids=tag["outstanding"]+int(positive)
        # Budget even three lost fields with their own fresh local
        # captures. The service slot is never oversubscribed.
        repairs=3
        t=elapsed+(m+c)*legs+(ids+repairs)*(p+a+2*c)+h+p+a+2*c
        branches[key]=dict(seconds=t,motion=(1+legs)*m+h,sends=ids+repairs+1,
                           charged_legs=1+legs,limiting_route=fixed+list(worst))
    high={key:max(row[key] for row in branches.values()) for key in ("seconds","motion","sends")}
    why=("requests" if high["sends"]>s.sends else "time" if high["seconds"]>=s.remaining else
         "motion" if high["motion"]>=s.motion_left else "covered")
    return dict(ok=why=="covered",why=why,branches=branches,**high)


def expectation(tag,samples,age,forward,reverse,fee,minimum,*,marginal=False):
    """Paired cost until meeting again. Give each development layout one vote.

    On a change of order or a positive the body returns before the ordinary
    response is executed. Later obligations therefore coincide. Include
    one additional wholly adverse layout on every leave-one-layout-out fit.
    """
    if not tag or not all(isfinite(x) and x>=0 for x in (age,forward,reverse,fee)) or min(forward,reverse)<=0:
        return dict(reason="unsupported-boundary")
    keys=["count","n"] if marginal else list(tag)
    groups=defaultdict(list)
    active=[]
    off=0
    for q in samples:
        if any(q[k]!=tag[k] for k in keys):
            continue
        time=q["duration"]
        if (not isfinite(time) or time<=0 or q["response"] not in
                ("use","restore","timeout","network_error")):
            return dict(reason="unsupported-response")
        if time<=age:
            continue
        active.append(q)
        if q["response"] in ("timeout","network_error"):
            value=0.
            off+=1
        elif q["response"]=="use":
            value=min(forward,max(0.,time-age-fee))-fee
        else:
            # Charge both directions, granting no overlap credit for an
            # unnecessary flight. The model cannot get an extra turn here.
            value=-forward-reverse-fee
        groups[q["group"]].append(value)
    if len(groups)<3 or len(active)<minimum:
        return dict(reason="no-corresponding-history",layouts=len(groups),rows=len(active))
    costs={k:mean(v) for k,v in groups.items()}
    pressure=-forward-reverse-fee
    scenarios=[]
    for excluded in [None]+sorted(groups):
        kept=[v for k,v in costs.items() if k!=excluded]
        scenarios.append(mean(kept+[pressure]))
    return dict(reason="matched",gain_s=min(scenarios),raw_s=mean(costs.values()),layouts=len(groups),
                rows=len(active),unavailable=off,restore=sum(q["response"]=="restore" for q in active),
                pressure_s=pressure,conservative_cases=len(scenarios),unconditional=marginal)


def select(s,target,via,costs,opt,method):
    tag=context(s)
    proof=capacity(s,target,via,opt)
    decision=dict(at=s.at,target=target,via=via,proof=proof,context=tag,selected="wait",
                  why=proof["why"],age=s.age)
    if not proof["ok"]:
        return decision
    if method in ("prefetch","without-history"):
        return dict(decision,selected="move",why="fixed-legal")
    one=costs.travel(s.at,via)
    undo=costs.travel(via,s.at)
    response=expectation(tag,costs.prior.get("final_survey_returns",()),s.age,one,undo,
                         opt["compute_ms"]/1000.,opt["min_rows"],
                         marginal=opt.get("marginal_survey",False))
    accept=(response["reason"]=="matched" and response["gain_s"]>opt["margin"])
    return dict(decision,selected="move" if accept else "wait",estimate=response,forward_s=one,
                reverse_s=undo,why="early-return" if accept else response["reason"]
                if response["reason"]!="matched" else "preserve")


def dispatch(loop,s,target,signal,task,selection):
    """Consider only already released work. Never replace an admitted full move."""
    from dataclasses import replace
    r=loop.robot
    flight=r.flight
    if (not loop.options.get("survey_transit") or not context(s) or not target
            or task.done() or not r.fresh() or r.active()!=s.at or not loop.ledger.permits(target)
            or loop.method in ("common","without-early","without-transit")
            or any(v["key"]==target for v in flight.frames.values())):
        return None
    started=perf_counter()
    try:
        step=first_observed(r.snapshot()["position"],flight.goals[target],flight.visited,
                            flight.platform.check_goal)
    except (ValueError,RuntimeError):
        return None
    if step is None and selection["selected"]!="wait":
        # The full regular advance was available; leave it untouched.
        return None
    via=step[0] if step else target
    now=monotonic()
    current=replace(s,age=now-signal.sent_at,remaining=r.execution_deadline_monotonic-now,
                    motion_left=r.motion_limit-flight.motion)
    decision=select(current,target,via,r.costs,loop.options,loop.policy_method)
    decision["compute_s"]=perf_counter()-started
    if (monotonic()-signal.sent_at>loop.options["compute_ms"]/1000.
            or selection["compute_s"]+decision["compute_s"]>loop.options["compute_ms"]/1000.):
        decision.update(selected="wait",why="calculation-limit")
    r.log("survey-transfer-choice",step=loop.step,**decision)
    proof=decision["proof"]
    if (decision["selected"]!="move" or task.done() or r.active()!=s.at or not r.fresh()
            or loop.ledger.offer!=s.order or loop.ledger.facts!=s.facts
            or loop.ledger.violations or loop.ledger.conflict or not loop.ledger.permits(target)
            or step and flight.visited.get(via)!=step[1]
            or loop.model.request_budget.limit-loop.model.calls!=s.sends
            or proof["motion"]>=r.motion_limit-flight.motion
            or proof["seconds"]>=r.execution_deadline_monotonic-monotonic() or task.done()):
        return None
    event=dict(at=s.at,via=via,target=target,step=loop.step)
    r.log("survey-transfer-start",sent=signal.sent_at,**event)
    if task.done():
        r.log("survey-transfer-cancel",**event)
        return None
    from .departure import launch
    t=monotonic()
    act=(lambda:flight.move(via,single=True,waypoint=step[1])) if step else (lambda:r.move(target,single=True))
    if not launch(loop,task,act,proof=proof)[0]:
        r.log("survey-transfer-cancel",**event)
        return None
    if step:
        r.costs.update(s.at,via,monotonic()-t)
    if not r.fresh() or r.active()!=via:
        raise RuntimeError("No authorized arrival on survey decision")
    loop.survey_tail=frozenset(s.work()[1:]+[detail(s.at)])
    r.log("survey-transfer-end",**event)
    return event


def settle(loop,moved,reply,source,before):
    """Retain a useful transfer or restore before running the original order."""
    r=loop.robot
    ledger=loop.ledger
    origin,target=moved["at"],moved["target"]
    if (r.active()!=moved["via"] or not r.fresh() or ledger.violations or ledger.conflict):
        raise RuntimeError("Changed study epoch or disputed record")
    action=(reply.get("action") or {}) if isinstance(reply,dict) else {}
    agreed=(isinstance(action,dict) and action.get("type")=="move"
            and r.resolve(action.get("goal"))==target and not reply.get("report"))
    if (agreed and r.intent==before and ledger.facts.get(origin) is False
            and ledger.rows[origin]["evidence_image_id"]==source
            and ledger.permits(target) and target not in ledger.facts):
        r.log("survey-transfer-continued",source=source,**moved)
        return
    if not ledger.permits(origin):
        raise RuntimeError("Changed survey access")
    r.log("survey-transfer-restore",**moved)
    r.move(origin)
    if r.active()!=origin or not r.fresh():
        raise RuntimeError("Survey position not restored")
    if origin not in ledger.facts:
        loop.recovery_due=origin
        loop.survey_retry=origin


def hold_missing(loop,at,reply):
    """A pending local recapture was charged, an intervening flight was not."""
    if not loop.survey_retry:
        return None
    if loop.survey_retry in loop.ledger.facts:
        loop.survey_retry=None
        loop.recovery_due=None
        return None
    if (at!=loop.survey_retry or loop.robot.active()!=at or not loop.robot.fresh()
            or not loop.ledger.permits(at) or loop.ledger.conflict or loop.ledger.violations):
        raise RuntimeError("Survey repair is no longer authorized at this pose")
    action=(reply.get("action") or {}) if isinstance(reply,dict) else {}
    if not isinstance(action,dict) or action.get("type")!="move":
        return None
    # Keep the unmodified response in the record and report the rejected
    # command back to the original agent. No extra or repeated inference.
    loop.robot.log("survey-transfer-hold",step=loop.step,at=at,
                   requested=loop.robot.resolve(action.get("goal")))
    return dict(ok=False,note="本工位的判断仍未确认。原移动未执行，已留在原工位补拍，请先核对新照片。",
                pending=[r.name for r in loop.ledger.outstanding],**loop.robot.snapshot())
