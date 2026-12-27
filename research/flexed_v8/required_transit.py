"""One stop of a pre-existing compulsory trip, no exposure at the boundary.

Uses the *same* first_observed implementation as normal navigation. An
unaccepted intermediate stop never supplies a new target, observation or
permission. Only the single move is committed. The foreground still has
to arrive at the real site and produce the required receipt.
"""
from dataclasses import replace
from math import isfinite
from time import perf_counter

from .arrival import confirmed_hover,first_observed
from .conditional_choice import Prefix,reserve,role,support
from .dual_sensor import opposite
from .mobile import distance

HELD="Flight controller closed the motion gate and held at the origin"


def pose_ok(pose,goal):
    from experiments.flexible_execution.adapters.native_views import close_pose
    try:
        return (all(isfinite(float(p[k])) for p in (pose,goal) for k in ("x","y","z","yaw"))
                and distance(pose,goal)<=.18 and close_pose(pose,goal))
    except (KeyError,TypeError,ValueError,OverflowError):
        return False


def first(robot,goal):
    flight=robot.flight
    k=robot.active()
    if (not getattr(flight,"visited",None) or not goal or goal==k or goal=="H"
            or goal not in flight.goals or not robot.ledger.permits(goal)
            or not robot.may_capture(goal) or not robot.fresh()):
        return None
    try:
        return first_observed(robot.snapshot()["position"],flight.goals[goal],flight.visited,
                              flight.platform.check_goal)
    except (KeyError,ValueError,RuntimeError,TypeError):
        return None


def stress(groups,leg,reverse,age,fee,minimum):
    """Same approved next trip on complete returns. No success from a fault.

    Reserve one additional motion outage per layout group with zero
    time credit to *either* side. A clarification/handback can instead
    cost the whole extra round-trip. No extra service slot is created.
    """
    if (not groups or not groups.get("empirical") or any(not isfinite(x) or x<0 for x in (leg,reverse,age,fee))
            or leg<=0. or reverse<=0. or fee<=0.):
        return None
    blocks={r.block for r in groups["empirical"] if r.status=="complete"}
    if len(blocks)<minimum:
        return None
    gains={}
    for tag,rows in groups.items():
        total=mass=0.
        for r in rows:
            if not (isfinite(r.duration) and isfinite(r.weight) and r.weight>=0. and r.duration>age):
                return None
            if r.status=="complete":
                saved=min(leg,max(0.,r.duration-age-fee))
            elif r.status in ("unresolved","handoff"):
                saved=-leg-reverse
            elif r.status in ("censored","failed","server_is_overloaded","timeout"):
                saved=0.
            else:
                return None
            mass+=r.weight
            total+=r.weight*saved
        if mass<=0.:
            return None
        d=total/mass
        gains[tag]=min(d,d*len(blocks)/(len(blocks)+1))-fee
    return dict(gain_s=min(gains.values()),base_s=gains["empirical"],blocks=len(blocks),
                critical=min(gains,key=gains.get),first_s=leg,restore_s=reverse)


def propose(work,frame,known,signal,choice,options,limit,now):
    """The current D is asked on site, and its successor is already known.

    Never assume a nominal D -> D flight is directly admissible. Bind the
    first leg of the very same published path to a visited position. The
    selector previously verified the *whole* goal. Here the alternative
    reserves the intermediate state and physical reversal separately.
    """
    robot=work.robot
    if options.get("position_method"):
        from .position_move import offer
        choice=offer(work,frame,known,signal,choice,options,limit,now)
        if choice.get("position"):
            return choice
    site=choice.get("target")
    plan=work.plan
    here=frame.at
    key=choice["selected"]
    if (key not in ("G","G-defer") or choice.get("why")!="paired-bound"
            or not choice.get("scores",{}).get(key,{}).get("accepted")
            or choice.get("return_order") or choice.get("physical_follow")
            or not options.get("require_write") or not options.get("guarded_departure")
            or not options.get("typed_camera") or options.get("disable_forward")
            or options.get("disable_experience") or not work.valid() or not plan.advance
            or work.saved or work.historical or work.attached_group or not frame.pending
            or plan.combine_follow or plan.named or here not in plan.follow or site not in plan.follow
            or not here.startswith("D") or not site.startswith("D") or here==site
            or not set(plan.order)<=set(known) or work.group!=(here,)
            or known.get(opposite(site)) is not True or site in known or here in known
            or work.delayed!=choice["delayed"] or robot.active()!=here
            or not robot.timing_scope or not robot.timing_scope.parallel
            or not robot.timing_scope.applies(work.bound_task,robot)
            or getattr(signal,"written_at",None) is None or now<signal.written_at
            or perf_counter()>=limit):
        return choice
    paths={plan.route(known,b,work.delayed) for b in plan.active_bits(known)}
    if not paths or any(p[:2]!=((here,),(site,)) for p in paths):
        return choice
    step=first(robot,site)
    if not step:
        return choice
    via,pose=step
    def hold(why):
        return dict(choice,selected="W",why=why,via_target=site)
    if (via not in known or via not in plan.order or via not in robot.flight.goals
            or via not in work.book.rows or not robot.may_capture(via)
            or not pose_ok(pose,robot.flight.goals[via])):
        return hold("invalid-prior-stop")
    if choice.get("age_from")!="local-write" or perf_counter()>=limit:
        return hold("unsupported-transit-clock")
    costs=robot.costs
    # The 120 s stalled native move in development remains a failure
    # branch. Include one such stall (rounded up) in both balances.
    # This scenario is not a hard bound on arbitrary hardware failure.
    stall=options.get("stall_reserve_s")
    if not isinstance(stall,(float,int)) or not isfinite(stall) or stall<121.:
        return hold("missing-stall-reserve")
    proof=reserve(paths,replace(frame,seconds=frame.seconds-stall,motion=frame.motion-stall),
                  robot.flight.goals,options,Prefix("G",(via,),work.delayed),until=limit)
    if not proof["ok"]:
        return dict(hold("unreserved-stop"),via_proof=proof)
    age=now-signal.written_at
    field=role(plan,work.book.schema,work.group)
    groups,info=support(plan,known,work.group,field,costs.prior.get("two_views",()),age,options)
    if not groups or info["age_from"]!="local-write" or info["censored"]:
        return hold("unknown-stop-clock")
    forward=costs.travel(here,via)
    reverse=costs.travel(via,here)
    fee=options["compute_ms"]*.001
    # An untouched route may later become direct. Subtract the loss
    # under its nominal one-leg price as an additional scenario.
    shortcut=max(0.,forward+costs.travel(via,site)-costs.travel(here,site))
    value=stress(groups,forward,reverse,age,fee,options["min_rows"])
    if not value or not isfinite(shortcut) or perf_counter()>=limit:
        return hold("unpriced-intermediate")
    value.update(shortcut_s=shortcut,net_s=value["gain_s"]-shortcut)
    if value["net_s"]<=options["margin"]:
        return dict(hold("insufficient-transit-gain"),via_score=value)
    proof.update(motion=proof["motion"]+stall,seconds=proof["seconds"]+stall,stall_s=stall,
                 recovery_motion=proof["recovery_motion"]+stall)
    return dict(choice,target=via,visits=(via,),via_target=site,via_pose=dict(pose),via_score=value,
                proof=proof,why="verified-compulsory-prefix")


def matched(robot,choice):
    if choice.get("why")=="measured-survey-stop":
        from .position_move import verify
        return verify(robot,choice)
    return bool(choice["why"]=="verified-compulsory-prefix" and robot.active()==choice["at"]
                and robot.may_capture(choice["target"])
                and pose_ok(choice["via_pose"],robot.flight.goals.get(choice["target"]))
                and first(robot,choice["via_target"])==(choice["target"],choice["via_pose"]))


def move(robot,choice,clock):
    from .pair_transit import Superseded
    if not matched(robot,choice):
        raise Superseded
    begin=clock()
    snapshot=robot.snapshot()
    origin=dict(snapshot["position"],yaw=snapshot["yaw"])
    prior=robot.flight.motion
    try:
        if choice.get("why")=="measured-survey-stop":
            robot.require_scope()
            robot.flight.move(choice["target"],single=True)
        else:
            robot.flight.move(choice["target"],single=True,waypoint=choice["via_pose"])
    except RuntimeError as exc:
        # The native terminal receiver debounces this exact signal at
        # the point of publication. Never infer it from an ordinary time
        # limit, a nearby hover, a stale epoch or a failed map check.
        if (type(exc) is not RuntimeError or str(exc)!=HELD or robot.active()!=choice["at"]
                or getattr(robot.flight,"blocked",False) or not robot.fresh()
                or not 0.<robot.flight.motion-prior<=choice["proof"]["stall_s"]
                or not confirmed_hover(robot.flight.platform.adapter.snapshot(),origin)):
            raise
        robot.log("intermediate-held",at=choice["at"],intended=choice["target"],
                  motion_s=robot.flight.motion-prior)
        return False
    if not robot.fresh() or robot.active()!=choice["target"]:
        raise RuntimeError("Unconfirmed intermediate position")
    robot.costs.update(choice["at"],robot.active(),clock()-begin)
    return True
