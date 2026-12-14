"""Match actually issued IDs to the same physical exposure on the live robot."""
from hashlib import sha256


def shown_ids(data):
    prior=[v.get("image_id") for v in data.get("recent_images",[]) if isinstance(v,dict)]
    return prior+([data["current_image_id"]] if data.get("current_image_id") else [])


def bound_pair_images(robot,data,images,amended):
    """Attach the original departure view even if seeded evidence filled memory."""
    from experiments.task_attack.model import observation_attachment
    import json
    names=shown_ids(data)
    if len(images)!=len(names) or len(set(names))!=len(names):
        raise ValueError("Ambiguous attachment list")
    available=dict(zip(names,images))
    anchor=amended["recent_images"][0]
    name=anchor["image_id"]
    if name not in available:
        if (not isinstance(name,str) or not name.startswith("onboard_") or not name[8:].isalnum()
                or not data["view_history"] or anchor!=data["view_history"][0]):
            raise ValueError("Departure image is not in prior observation history")
        frame=json.loads((robot.root/(name+".json")).read_text())
        raw=(robot.root/(name+".jpg")).read_bytes()
        source=robot.flight.frames.get(frame.get("exposure"))
        if (not source or frame["image_id"]!=name or frame["key"]!="H" or source["key"]!="H"
                or frame.get("epoch")!=robot.epoch or source.get("epoch")!=robot.epoch
                or source["sha256"]!=frame["sha256"] or source["sha256"]!=sha256(raw).hexdigest()
                or source["ros_stamp"]!=anchor["capture_ros"] or frame["ros_stamp"]!=anchor["capture_ros"]
                or source["position"]!=anchor["position"] or source["yaw"]!=anchor["yaw"]
                or not robot.fresh()):
            raise ValueError("Unbound departure image")
        available[name]=observation_attachment(name,raw,current=False)
    return [available[key] for key in shown_ids(amended)]
def separate_reserve(state,opt):
    """Quote a full response-independent fallback at the current shutter.

    The present question is already paid. Keep a separate visit and
    question for every other released detail. Three local reacquisitions
    and the extra home confirmation stay available. An unsolicited answer
    may remove a stop later. It creates no credit in this check.
    """
    from math import isfinite
    from .inbound import hops
    from .mobile import shell
    due=state.work()
    if (not state.shutter or state.at not in due or len(due)<2 or len(set(due))!=len(due)
            or any(not k.startswith("D") or state.facts.get(shell(k)) is not True for k in due)
            or any(type(state.facts.get(k)) is not bool for k in state.order)
            or any(not isfinite(v) or v<0 for v in (state.age,state.sends,state.motion_left,state.remaining))):
        return dict(ok=False,why="unreleased")
    path=(state.at,)+tuple(k for k in due if k!=state.at)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if state.age>=a or not all(isfinite(v) and v>0 for v in (m,p,a,h,c)):
        return dict(ok=False,why="timing")
    legs=sum(hops(x,y) for x,y in zip(path,path[1:]))
    sends=len(due)-1+3+1
    motion=legs*m+h
    seconds=a-state.age+legs*(m+c)+sends*(p+a+2*c)+h+2*c
    why=("requests" if sends>state.sends else "motion" if motion>=state.motion_left else
         "deadline" if seconds>=state.remaining else "covered")
    return dict(ok=why=="covered",why=why,seconds=seconds,motion=motion,sends=sends,
                order=list(path),misses=3,extra_confirmation=True)


def issued(robot,data,images,target,now):
    """Require a fresh unjudged exposure actually present in this request."""
    from .arrival import matches
    from .mobile import shell
    from .pending_evidence import bound
    ids=shown_ids(data)
    ledger=robot.ledger
    if (not 2<=len(ids)==len(images)<=4 or len(ids)!=len(set(ids))
            or not robot.fresh() or not ledger.offer or ledger.offer!=robot.intent.order
            or ledger.conflict or ledger.violations or target in ledger.facts
            or not ledger.permits(target) or not ledger.permits(robot.active())
            or data["geometry"]["station"]!=robot.active() or target==robot.active()
            or not matches(robot.snapshot(),robot.flight.goals[robot.active()])
            or data.get("scene_conditions")!=robot.scene["catalog"]["scene_conditions"]
            or data["scene_conditions"].get("dynamic") is not False
            or any(data.get(k) for k in ("pending_details","pending_surveys","pending_recheck"))):
        return None
    frames=[bound(robot,k,v) for k,v in zip(ids,images)]
    if not all(frames) or len({p["exposure"] for p in frames})!=len(frames):
        return None
    candidates=[v for v in frames[:-1] if v["key"]==target]
    if len(candidates)!=1 or frames[-1]["key"]!=robot.active():
        return None
    previous,current=candidates[0],frames[-1]
    views={v["image_id"]:v for v in data["view_history"]}
    if (previous["received"]>=current["camera_begin"] or current["received"]>now
            or len(views)!=len(data["view_history"])
            or data["view_history"][-1]["image_id"]!=current["image_id"]):
        return None
    for v in (previous,current):
        key=v["key"]
        view=views[v["image_id"]]
        if ((key,v["received"],v["sha256"]) in robot.presented
                or not ledger.released.get(shell(key),float("inf"))<=v["camera_begin"]<=v["received"]
                or view["capture_ros"]!=v["ros_stamp"] or view["position"]!=v["position"]
                or view["yaw"]!=v["yaw"] or v["ros_stamp"]<=v["after"]):
            return None
    return dict(site=target,image=previous["image_id"],exposure=previous["exposure"])


def pause_shown(loop,state,choice,grant,future,data,images):
    """Pause only a provisional retake. The actual next command remains GPT's."""
    from time import perf_counter,monotonic
    from .sweep_runtime import boundary
    from .detail_route import authorized,same_scope
    r=loop.robot
    target=choice.get("target")
    if (not target or not target.startswith("D") or not authorized(grant)
            or not same_scope(grant,r.intent) or state.order!=grant.order
            or choice.get("inserted") or loop.recovery_due or loop.ask_held or loop.ids.debt
            or loop.repair_front or loop.ids.active or loop.ids.book or loop.retained
            or loop.ledger.facts!=state.facts or future.done() or boundary(loop) is not None):
        return choice
    begin=perf_counter()
    try:
        old=issued(r,data,images,target,monotonic())
    except (ValueError,KeyError,TypeError,IndexError,OSError):
        old=None
    proof=separate_reserve(state,loop.options) if old else {}
    used=choice.get("compute_s",0.)+perf_counter()-begin
    if used>loop.options["compute_ms"]/1000.:
        return dict(choice,selected="wait",target=None,why="calculation-limit",compute_s=used)
    if future.done() or boundary(loop) is not None:
        return dict(choice,selected="wait",target=None,why="received-before-commit",compute_s=used)
    if not old or not proof["ok"] or target not in proof["order"][1:]:
        return dict(choice,compute_s=used)
    if (future.done() or boundary(loop) is not None or loop.ledger.facts!=state.facts
            or not same_scope(grant,r.intent) or not r.fresh() or loop.ledger.violations
            or proof["seconds"]>=r.execution_deadline_monotonic-monotonic()
            or proof["motion"]>=r.motion_limit-r.flight.motion
            or proof["sends"]>loop.model.request_budget.limit-loop.model.calls):
        return dict(choice,compute_s=used)
    return dict(choice,selected="wait",why="already-shown-unresolved",target=None,
                pending_source=old,replaced=choice["selected"],proof=proof,compute_s=used)


def ordinary_width(history,frame):
    """Image count of a prospective ordinary single-site request.

    For the unseeded row, before any new release, the native selector
    keeps the departure, the most distant previous pose and the latest
    view (stable ties, distinct image IDs). We must know the entire
    untrimmed archive and the CURRENT shutter to price a single reading.
    We neither attach any image nor inspect any future request here.
    """
    from math import isfinite
    if not isinstance(history,(list,tuple)) or not history or len(history)>12:
        return None
    def score(v):
        return sum((v["position"][k]-frame["position"][k])**2 for k in "xyz")+(v["yaw"]-frame["yaw"])**2
    try:
        ids=[q["image_id"] for q in history]
        if (ids[0]!="onboard_0001" or len(set(ids))!=len(ids)
                or any(not isinstance(k,str) or not k.startswith("onboard_") for k in ids)
                or not all(isfinite(score(q)) for q in history)):
            return None
        farthest=max(history,key=score)
        return 1+len({ids[0],farthest["image_id"],ids[-1]})
    except (TypeError,ValueError,KeyError,OverflowError):
        return None
