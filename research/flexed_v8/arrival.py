"""Re-identify a stationary observation pose in the local CPU simulator only.

Never command motion or change the planner. A rejected goal or trajectory is
not evidence of a new viewpoint. The exceptional case measured in row-dev01
left the simulated vehicle stopped within millimetres of the requested site.
"""
from math import atan2, cos, dist, sin

NEAR_STOP="Original planner stopped this request: replan fail too much. Emergency stop."


def matches(s,goal):
    angle=s["yaw"]-goal["yaw"]
    return (dist([s["position"][k] for k in "xyz"],[goal[k] for k in "xyz"])<=.10
            and abs(atan2(sin(angle),cos(angle)))<=.10)


def confirmed_hover(state,goal):
    return bool(state.get("mode")=="gazebo" and state.get("connected") and state.get("planning_ready")
        and state.get("flight_mode")=="HOVERING" and not state.get("command_error")
        and state.get("planning_request_pending") is False and matches(state,goal))


def reconcile(backend,goal,error,epoch):
    """After native hold, require native dwell, measured hover, fresh map and scene."""
    if (str(error)!=NEAR_STOP or not epoch or backend.evidence_scene_epoch()!=epoch
            or not matches(backend.adapter.snapshot(),goal)):
        raise error
    state=backend.wait_motion(goal,timeout=3.)
    if not confirmed_hover(state,goal):
        raise error
    backend.check_goal(goal)
    after=backend.adapter.snapshot()
    if not confirmed_hover(after,goal) or backend.evidence_scene_epoch()!=epoch:
        raise error
    return after
def unobserved(error):
    return (getattr(error,"code",None)=="goal_unobserved" and
            (getattr(error,"evidence",None) or {}).get("map_query_reason")=="not_known_free")
def first_observed(current,target,visited,query):
    """Return the first step of the original route, or None for a direct leg."""
    def distance(a,b):
        return dist([a[k] for k in "xyz"],[b[k] for k in "xyz"])
    try:
        query(target)
        return None
    except ValueError as exc:
        if not unobserved(exc):
            raise
        for k,p in sorted(visited.items(),key=lambda item:distance(item[1],target)):
            if not k.startswith("S") or distance(p,target)+.5>=distance(current,target):
                continue
            try:
                query(p)
            except ValueError as sub:
                if not unobserved(sub):
                    raise
                continue
            return k,p
        raise


def via_observed(current,target,visited,query,move,emit):
    """Follow the same previously observed, individually rechecked stops."""
    remaining=dict(visited)
    for _ in range(len(remaining)+1):
        step=first_observed(current,target,remaining,query)
        if step is None:
            return
        chosen,waypoint=step
        remaining.pop(chosen)
        emit("observed-via",site=chosen,goal=target,waypoint=waypoint)
        current=move("via-"+chosen,waypoint)
    raise RuntimeError("No remaining admitted waypoint")
