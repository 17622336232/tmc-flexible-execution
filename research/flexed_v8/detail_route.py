"""Authorize a delayed close-up question, including a failed transfer.

There is no pending service when this intervention is proposed. Reach at
most one already observed S point before a fresh map check. A deferred
exposure stays unsent until both poses have actually been reached.
"""
from hashlib import sha256
from math import isfinite
from time import monotonic,perf_counter

from .arrival import matches,first_observed
from .detail_pair import route,select,witness
from .inbound import hops
from .mobile import distance,shell


NOTICE="""
可在 work 另给 "on_pair":"released_pair"。与 on_order、on_owed 均有效时，允许在正面全已判完后，
先后取得两张已放行的近照再合问，可经已到过的正面中转。仍按回包决定后续。
若该合问只记录一项且选择 record，允许回访漏读项补拍。取消任一授权或要求立即执行即停用。可不授权。
"""


def authorized(grant):
    return bool(grant.order and grant.on_pair and grant.on_owed and grant.on_order)


def cover(s,via,opt,misses=3):
    """At a via the route may fail even with a legal departure. Bound both tails.

    The undo branch pays for a fresh origin exposure and a single-question
    schedule with the *same* omission allowance, plus final confirmation.
    No intermediate stop or repeat image can discharge a field.
    """
    pair=route(s)
    if (len(pair)!=2 or via not in s.order or s.age!=0 or type(misses) is not int or not 0<=misses<=3
            or any(not isfinite(opt[k+"_bound"]) or opt[k+"_bound"]<=0 for k in
                    ("move","check","photo","service","home"))):
        return dict(ok=False,why="scope")
    a,b=pair
    if not int(b[1:])<=int(via[1:])<int(a[1:]):
        return dict(ok=False,why="outside")
    full=witness(s,(pair,),opt,misses)
    single=witness(s,((a,),(b,)),opt,misses)
    if "seconds" not in full or "seconds" not in single:
        return dict(ok=False,why="invalid")
    m,c,p=(opt[k+"_bound"] for k in ("move","check","photo"))
    reverse=hops(via,a)
    # Use a checked single leg for undo. Reserve the slower public
    # fallback too; its price is never used to grant its clearance.
    retry=dict(seconds=single["seconds"]+(1+reverse)*(m+c)+p+c,
               motion=single["motion"]+(1+reverse)*m,sends=single["sends"])
    branches=dict(complete={k:full[k] for k in retry},restore=retry)
    peak={k:max(leaf[k] for leaf in branches.values()) for k in retry}
    why=("requests" if s.sends<peak["sends"] else "motion" if s.motion_left<=peak["motion"] else
         "time" if s.remaining<=peak["seconds"] else "covered")
    return dict(ok=why=="covered",why=why,via=via,branches=branches,misses=misses,**peak)


def fits(loop,proof):
    r=loop.robot
    return bool(loop.model.request_budget.limit-loop.model.calls>=proof["sends"]
        and r.motion_limit-r.flight.motion>proof["motion"]
        and r.execution_deadline_monotonic-monotonic()>proof["seconds"])


def at_pose(r,k):
    return bool(r.fresh() and r.active()==k and matches(r.snapshot(),r.flight.goals[k]))


def frame_ok(r,photo,geometry,site):
    raw=r.flight.frames.get(photo["exposure"])
    return bool(raw and raw["key"]==site==photo["key"]==geometry["station"]
        and photo["epoch"]==raw["epoch"]==r.epoch
        and photo["sha256"]==raw["sha256"]==sha256(photo["data"]).hexdigest()
        and raw["received"]==photo["received"] and raw["camera_begin"]==photo["camera_begin"]
        and raw["ros_stamp"]==photo["ros_stamp"] and photo["ros_stamp"]>photo["after"]
        and 0<=r.ledger.released.get(shell(site),float("inf"))<=photo["camera_begin"]<=photo["received"]<=monotonic()
        and matches(geometry,r.flight.goals[site]) and matches(photo,r.flight.goals[site]))


def current(loop,s,grant,at):
    r=loop.robot
    last=r.last_return or {}
    return bool(at_pose(r,at) and r.intent==grant and authorized(grant)
           and last.get("step")==loop.model.calls==loop.step and not last.get("stop",True)
           and last.get("type")=="move" and last.get("to") in route(s)
           and loop.model.request_budget.limit-loop.model.calls==s.sends
           and grant.order==s.order==r.ledger.offer and s.facts==r.ledger.facts
           and not r.ledger.conflict and not r.ledger.violations
           and all(r.ledger.permits(k) for k in route(s))
           and r.scene["catalog"]["scene_conditions"].get("dynamic") is False)


def inspect_path(r,b,span):
    """The normal map is the only source of clearance. No speculative bypass."""
    try:
        observed=first_observed(r.snapshot()["position"],r.flight.goals[b],
                                r.flight.visited,r.flight.platform.check_goal)
        if not observed:
            return "direct",None
        name,x=observed
        if (not r.ledger.permits(name) or r.flight.visited.get(name)!=x
                or distance(x,r.flight.goals[b])>span or not matches(
                    dict(position=x,yaw=x["yaw"]),r.flight.goals[name])):
            return "unsupported",None
        return "via",(name,dict(x))
    except (KeyError,RuntimeError,ValueError):
        return "refused",None


def transfer(loop,s,grant,waypoint,proof):
    """Move only to the admitted S point. Recheck goal or return to source."""
    r=loop.robot
    origin,dest=route(s)
    via,pose=waypoint
    cfg=loop.options
    if (r.flight.visited.get(via)!=pose or not r.ledger.permits(via) or not proof["ok"]
            or not current(loop,s,grant,origin) or not fits(loop,proof)):
        return "no-clearance"
    try:
        r.flight.platform.check_goal(pose)
    except (RuntimeError,ValueError):
        return "no-clearance"
    if not current(loop,s,grant,origin) or not fits(loop,proof):
        return "no-clearance"
    r.log("detail-route-start",step=loop.step+1,origin=origin,via=via,target=dest,proof=proof)
    start=monotonic()
    r.flight.move(via,single=True,waypoint=pose)
    r.costs.update(origin,via,monotonic()-start)
    if not current(loop,s,grant,via):
        raise RuntimeError("Unverified intermediate pose or lost grant")
    after=perf_counter()
    # The full witness already counted at least two forward legs.
    def remaining(branch):
        bound=proof["branches"][branch]
        return dict(bound,motion=bound["motion"]-cfg["move_bound"],
                 seconds=bound["seconds"]-cfg["move_bound"]-cfg["check_bound"])
    admitted=r.single_leg(dest)
    proceed=admitted and current(loop,s,grant,via) and fits(loop,remaining("complete"))
    if not proceed:
        # Re-acquire a real new image back at origin. A failed restoration
        # cannot mark an old exposure as the current view.
        if not (current(loop,s,grant,via) and r.single_leg(origin) and fits(loop,remaining("restore"))):
            raise RuntimeError("No verified restoration from intermediate point")
        r.log("detail-route-check",step=loop.step+1,via=via,next=origin,compute_s=perf_counter()-after)
        r.move(origin,single=True)
        if not current(loop,s,grant,origin):
            raise RuntimeError("Could not reestablish origin pose")
        saved=loop.held[0]
        loop.held=r.observe()
        if (not frame_ok(r,*loop.held,origin) or loop.held[0]["exposure"]==saved["exposure"]
                or loop.held[0]["camera_begin"]<=saved["received"]):
            raise RuntimeError("Old image cannot be relabeled after restoring")
        r.log("detail-route-restored",step=loop.step+1,origin=origin,via=via,target=dest,
            previous=saved["exposure"],replacement=loop.held[0]["exposure"])
        return "restored"
    r.log("detail-route-check",step=loop.step+1,via=via,next=dest,compute_s=perf_counter()-after)
    return "continue"
def attempt(manager,loop,s,frame,geometry):
    """One decision by either policy. No partial exposure is credited."""
    start=perf_counter()
    r=loop.robot
    cfg=loop.options
    origin,dest=route(s)[:2]
    step=loop.step+1
    grant=r.intent
    def rejected(why):
        manager.clear()
        r.log("detail-route-declined",step=step,site=dest,why=why,compute_s=perf_counter()-start)
    if not current(loop,s,grant,origin) or not frame_ok(r,frame,geometry,origin):
        return rejected("no-authority-or-source")
    mode,waypoint=inspect_path(r,dest,cfg["leg_span"])
    if mode not in ("via","direct"):
        return rejected(mode)
    via=waypoint[0] if waypoint else None
    allowance=max(3,loop.protected)
    if loop.protected>3 or manager.misses<0:
        return rejected("repairs")
    contingency=cover(s,via,cfg,allowance) if via else None
    choice=select(s,r.costs,cfg,loop.policy_method,via=via)
    if contingency and not contingency["ok"]:
        choice.update(selected="single",why="restore-"+contingency["why"])
    choice["compute_s"]=perf_counter()-start
    if choice["compute_s"]>cfg["compute_ms"]/1000.:
        choice.update(selected="single",why="calculation-limit")
    r.log("detail-choice",step=step,first=frame["exposure"],pending=route(s),via=via,
          contingency=contingency,**choice)
    manager.clear()
    if choice["selected"]!="combine":
        return
    proof=choice["proof"]
    if (not current(loop,s,grant,origin) or loop.held[0] is not frame
            or not frame_ok(r,frame,geometry,origin) or not fits(loop,proof)
            or not via and not r.single_leg(dest)):
        r.log("detail-cancelled",step=step,site=dest,reason="stale")
        return
    if via:
        status=transfer(loop,s,grant,waypoint,contingency)
        if status!="continue":
            r.log("detail-cancelled",step=step,site=dest,reason=status)
            return
    if not current(loop,s,grant,via or origin):
        raise RuntimeError("Lost pair grant or observed pose")
    r.log("collect-detail-before-send",step=step,origin=origin,site=dest,via=via,exposure=frame["exposure"])
    r.move(dest,single=True)
    if not current(loop,s,grant,dest):
        raise RuntimeError("Unverified close-up arrival")
    second=r.observe()
    if (not frame_ok(r,*second,dest) or not current(loop,s,grant,dest)
            or not frame_ok(r,frame,geometry,origin)
            or second[0]["camera_begin"]<=frame["received"] or second[0]["ros_stamp"]<=frame["ros_stamp"]):
        raise RuntimeError("Unverified close-up sequence")
    loop.archive()
    key=loop.releases[-1]["image_id"]
    loop.held=second
    manager.active=(dict(frame,image_id=key),geometry,second[0])
    manager.attached_grant=grant
    # A later pair must obtain its own live resource check and permission.
    r.log("detail-route-saved",step=step,origin=origin,site=dest,source=key,
          via=via,exposure=frame["exposure"],second=second[0]["exposure"])


def may_repair(manager,loop,reply,prior_offer,at):
    """A returned field can settle a debt, never renew a lost motion grant."""
    r=loop.robot
    grant=manager.attached_grant
    action=reply["action"]
    if (not grant or not authorized(grant) or r.intent!=grant or grant.order!=prior_offer
            or prior_offer!=r.ledger.offer or not at_pose(r,at)
            or r.ledger.conflict or r.ledger.violations or reply.get("report")
            or action.get("immediate",False) is not False or action.get("type") not in ("move","record")
            or action.get("type")=="record" and set(action)!={"type"}):
        r.log("detail-repair-denied",step=loop.step,why="command-or-grant")
        return False
    return True
