"""A single measured route prefix shared by all remaining service sites.

The public navigation interface must independently return the same first
waypoint for every unserved alternative. Only the first movement is
advanced. No extra shutter and no target commitment before the real reply.
"""
from dataclasses import dataclass,replace
from itertools import permutations
from math import isfinite
from statistics import mean
from time import monotonic

from .arrival import first_observed
from .inbound import hops
from .mobile import shell


@dataclass(frozen=True)
class Prefix:
    source: str
    via: str
    members: tuple
    grant: object
    choice: str


def candidates(s):
    pending=tuple(s.work())
    if (not s.shutter or not 3<=len(pending)<=6 or s.at not in pending
            or len(s.order)!=len(set(s.order)) or len(s.order)>6
            or any(type(s.facts.get(k)) is not bool for k in s.order)
            or any(not k.startswith("D") or s.facts.get(shell(k)) is not True for k in pending)):
        return ()
    return tuple(k for k in pending if k!=s.at)


def shared(current,members,flight,probes=None):
    """No inference about map clearance from distance or a future observation."""
    if len(members)<2 or len(set(members))!=len(members):
        return None
    link=None
    for k in members:
        try:
            part=first_observed(current,flight.goals[k],flight.visited,flight.platform.check_goal)
        except (ValueError,RuntimeError,KeyError):
            return None
        if probes is not None:
            probes.append(dict(goal=k,first=part[0] if part else "direct",t=monotonic()))
        if not part or (link and part!=link):
            return None
        link=part
    return link


def capacity(s,via,opt):
    """Cover one intervening flight, any next instruction, and an undo.

    A recheck or loss of consent has a separate paid dispatch at the
    original site, even if the original answer was valid. Keep three
    local reread attempts and one final confirmation, with no credit
    for subsequent concurrency. Navigation still checks each directed leg.
    """
    rest=candidates(s)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if (not rest or via not in s.order or any(not isfinite(x) or x<=0 for x in (m,p,a,h,c))
            or any(not isfinite(x) or x<0 for x in (s.remaining,s.motion_left,s.sends,s.age))
            or type(s.sends) is not int or s.age>=a):
        return dict(ok=False,why="unsupported")
    first=max(a-s.age,m+c)+c
    def cover(undo):
        begin=s.at if undo else via
        tail=max(sum(hops(x,y) for x,y in zip((begin,)+seq,seq)) for seq in permutations(rest))
        legs=tail+(hops(via,s.at) if undo else 0)
        sends=len(rest)+4+int(undo)
        return dict(seconds=first+legs*(m+c)+sends*(a+p+2*c)+h+2*c,
                    motion=(legs+1)*m+h,sends=sends,hops=legs+1)
    routes={"continue":cover(False),"restore":cover(True)}
    bound={k:max(row[k] for row in routes.values()) for k in ("seconds","motion","sends")}
    why=("requests" if bound["sends"]>s.sends else "motion" if bound["motion"]>=s.motion_left
         else "time" if bound["seconds"]>=s.remaining else "covered")
    return dict(ok=why=="covered",why=why,branches=routes,repairs=3,confirmation=1,**bound)
def price(samples,s,forward,back,fee,minimum):
    """Remaining-blocked-time estimate conditional on an outstanding read.

    A favorable sample needs the current photo to be accepted and a move
    to one of the already released peers. Do not pool ordinary two-site
    jobs, image widths, joint reads, duplicates, or late extra actions.
    Failures get zero time benefit and reversals pay for both legs.
    Withhold each layout and charge one extra layout of reversals.
    """
    if (type(s.images) is not int or s.images not in (3,4)
            or not all(isfinite(x) and x>0 for x in (forward,back,fee))
            or not isfinite(s.age) or s.age<0):
        return dict(why="unsupported")
    by_layout={}
    seen=set()
    stops=0
    penalty=forward+back+fee
    for row in samples:
        key=row["group"],row["arm"],row["call"]
        if (key in seen or not all(key) or type(key[2]) is not int or key[2]<2
                or type(row["count"]) is not int or not 3<=row["count"]<=6
                or type(row["images"]) is not int or not 1<=row["images"]<=4):
            return dict(why="invalid-sample")
        seen.add(key)
        if row["images"]!=s.images:
            continue
        t,kind=row["duration"],row["status"]
        if (not isfinite(t) or t<=0 or kind not in ("continue","restore","timeout","network_error")):
            return dict(why="invalid-sample")
        if t<=s.age:
            continue
        if kind=="continue":
            amount=min(forward,max(0.,t-s.age-fee))-fee
        elif kind=="restore":
            amount=-penalty
        else:
            stops+=1
            amount=-fee
        by_layout.setdefault(key[0],[]).append(amount)
    details=dict(groups=len(by_layout),alive=sum(map(len,by_layout.values())),failed=stops,
                 forward_s=forward,reverse_s=back,includes_adverse_layout=True)
    if len(by_layout)<max(3,minimum):
        return dict(details,why="not-enough-layouts")
    means=[mean(group) for group in by_layout.values()]
    scenario=mean(means+[-penalty])
    gain=min(scenario,(sum(means)-max(means)-penalty)/len(means))
    return dict(details,why="measured",gain_s=gain,empirical_s=mean(means),stress_s=scenario)


def choose(s,via,costs,opt,mode):
    proof=capacity(s,via,opt)
    plan=dict(selected="wait",why=proof["why"],proof=proof)
    if not proof["ok"]:
        return plan
    if mode in ("without-history","prefetch"):
        return dict(plan,selected="transit",why="fixed-legal")
    if mode!="flexed":
        return dict(plan,why="outside-policy")
    quote=price(costs.prior.get("many_read_updates",()),s,costs.travel(s.at,via),
                costs.travel(via,s.at),opt["compute_ms"]/1000.,opt["min_rows"])
    if quote["why"]=="measured" and quote["gain_s"]>opt["margin"]:
        return dict(plan,selected="transit",why="history",price=quote)
    return dict(plan,why=quote["why"],price=quote)


def valid(loop,s,grant,peers):
    r=loop.robot
    return bool(r.fresh() and r.many_order and not loop.options.get("disable_many_order")
           and grant and grant.on_order and grant.on_owed and r.intent==grant
           and grant.order==r.ledger.offer==s.order and s.facts==r.ledger.facts
           and r.active()==s.at and not r.ledger.violations and not r.ledger.conflict
           and r.scene["catalog"]["scene_conditions"].get("dynamic") is False
           and r.ledger.permits(s.at) and all(r.ledger.permits(p) for p in peers)
           and not any(v["key"] in peers for v in r.flight.frames.values())
           and not loop.ask_held and not loop.recovery_due and not loop.retained
           and not loop.ids.active and not loop.ids.debt and not loop.ids.book and not loop.ids.suffix
           and not loop.repair_front and not loop.held and loop.protected<=3
           and loop.model.request_budget.limit-loop.model.calls==s.sends)
def attempt(loop,state,target,signal,task):
    """Release exactly one common movement, with fresh pre-commit checks."""
    from .departure import enabled,launch
    from .arrival import matches
    begin=monotonic()
    r=loop.robot
    opt=loop.options
    peers=candidates(state)
    grant=r.intent
    flight=r.flight
    deadline=signal.sent_at+opt["compute_ms"]/1000.
    probes=[]
    def decline(why):
        r.log("common-route-choice",step=loop.step,selected="wait",why=why,at=state.at,
              members=peers,probes=probes,compute_s=monotonic()-begin)
    if (not enabled(loop) or task.done() or target not in peers or not valid(loop,state,grant,peers)):
        return decline("no-shared-authority")
    origin=r.snapshot()
    if not matches(origin,flight.goals[state.at]):
        return decline("not-at-source")
    same=shared(origin["position"],peers,flight,probes)
    if not same or task.done():
        return decline("no-common-leg")
    via,pose=same
    now=monotonic()
    known=replace(state,age=now-signal.sent_at,remaining=r.execution_deadline_monotonic-now,
                  motion_left=r.motion_limit-flight.motion)
    plan=choose(known,via,r.costs,opt,loop.policy_method)
    if (task.done() or not valid(loop,known,grant,peers) or flight.visited.get(via)!=pose
           or not matches(dict(position=pose,yaw=pose["yaw"]),flight.goals[via])):
        plan.update(selected="wait",why="interrupted")
    if monotonic()>=deadline:
        plan.update(selected="wait",why="calculation-limit")
    fee=monotonic()-begin
    r.log("common-route-choice",step=loop.step,at=known.at,via=via,members=peers,initial=target,
          age=known.age,sends=known.sends,remaining=known.remaining,motion=known.motion_left,
          compute_s=fee,probes=probes,**plan)
    if (plan["selected"]!="transit" or task.done() or not valid(loop,known,grant,peers)
            or monotonic()>=deadline):
        return None
    mark=monotonic()
    yes,_=launch(loop,task,lambda:flight.move(via,single=True,waypoint=pose),
            proof=dict(plan["proof"],valid_until=deadline),event="common-route-start",
            step=loop.step,at=known.at,via=via,members=peers,initial=target,sent=signal.sent_at)
    if not yes:
        return None
    if not r.fresh() or r.active()!=via or not matches(r.snapshot(),pose):
        raise RuntimeError("Unconfirmed arrival at shared waypoint")
    r.costs.update(known.at,via,monotonic()-mark)
    r.log("common-route-end",step=loop.step,via=via)
    return Prefix(known.at,via,peers,grant,target)


def undo(loop,prefix):
    from .arrival import matches
    r=loop.robot
    if r.active()!=prefix.via or not r.fresh() or not r.ledger.permits(prefix.source):
        raise RuntimeError("No approved path to previous observation")
    r.log("common-route-restore",step=loop.step,origin=prefix.source,via=prefix.via)
    r.move(prefix.source)
    if not matches(r.snapshot(),r.flight.goals[prefix.source]) or r.active()!=prefix.source:
        raise RuntimeError("Original reading position not recovered")
    r.log("common-route-restored",step=loop.step,origin=prefix.source)


def settle(loop,prefix,reply,image):
    """Only an actual fresh command and bound reading may continue the trip."""
    r=loop.robot
    ledger=r.ledger
    action=reply.get("action") if isinstance(reply,dict) else None
    goal=r.resolve(action.get("goal")) if isinstance(action,dict) and action.get("type")=="move" else None
    live=r.intent
    if (goal in prefix.members and not reply.get("report") and r.active()==prefix.via and r.fresh()
            and live.order==ledger.offer==prefix.grant.order and live.on_order and live.on_owed
            and ledger.permits(goal) and goal not in ledger.facts
            and prefix.source in ledger.facts and ledger.rows[prefix.source]["evidence_image_id"]==image
            and not ledger.conflict and not ledger.violations):
        # The ordinary controller still needs to execute the real target.
        # No action is rewritten and no waypoint can produce evidence.
        r.log("common-route-continued",step=loop.step,via=prefix.via,target=goal,source=image)
        return None
    undo(loop,prefix)
    if prefix.source not in ledger.facts and not ledger.conflict and not ledger.violations:
        loop.recovery_due=prefix.source
        if loop.protected:
            loop.survey_retry=prefix.source
        if goal:
            return dict(ok=False,note="当前近照的判读仍未确认，已回到原拍摄位置。请核对此项和其余任务。",
                        pending=[v.name for v in ledger.outstanding],**r.snapshot())
    # A withdrawal, a record-only reply, or an alternative instruction
    # now finds the ordinary controller at its unmodified original pose.
    return None
