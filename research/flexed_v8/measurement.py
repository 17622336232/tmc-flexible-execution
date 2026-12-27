"""One observation-only channel for the three clients of the typed camera."""
from .attachments import shown_ids


def receipt_state(robot,data,shown,exposures,issued_at):
    """A move can finish in flight. It cannot change an issued camera task.

    Compare the original, still registered exposures and observation duties,
    including the authorization that was live at dispatch. This check also
    precedes any partial ingestion, confirmation or ordinary status handling.
    """
    from json import dumps
    scope=robot.timing_scope
    book=robot.ledger
    if (not scope or scope!=robot.original_measurement_scope
            or not scope.applies(data.get("authorized_task"),robot)
            or book.epoch!=robot.epoch or book.violations or book.conflict
            or not robot.dual_reader or not robot.typed_camera):
        return None
    questions=data.get("question_photos")
    if (not isinstance(questions,(list,tuple)) or not 1<=len(questions)<=4
            or (len(questions)>1 and not scope.combine) or len(questions)!=len(shown)
            or any(type(q) is not dict or not isinstance(q.get("view"),str)
                   or not isinstance(q.get("image_id"),str) for q in questions)
            or [q["image_id"] for q in questions]!=shown_ids(data)):
        return None
    stamps=[]
    for q in questions:
        token=q["image_id"]
        key=q["view"]
        meta=shown.get(token)
        exposure=exposures.get(token)
        if (not exposure or not meta or robot.flight.frames.get(exposure) is not meta
                or meta.get("key")!=key or meta.get("epoch")!=book.epoch or not book.permits(key)
                or not meta.get("sha256") or not 0<=meta.get("camera_begin",-1)
                   <=meta.get("received",-1)<=issued_at):
            return None
        stamps.append((token,exposure,key,meta["sha256"],meta["camera_begin"],meta["received"]))
    identity=(scope.instruction_hash,scope.parallel,scope.combine,scope.defer,scope.reusable,
              scope.independent_follow,repr(scope.camera),robot.epoch,book.sites,book.offer,
              book.rows,book.released,questions,stamps,data.get("current_image_id"),
              data.get("records"),data.get("geometry",{}).get("station"))
    return dumps(identity,allow_nan=False,sort_keys=True,separators=(",",":"))


def simplify_camera(robot,data,shown):
    """Keep the original request, prior readings, real poses, history and IDs.

    A question consumes only typed facts. The old navigation mesh, planner
    memory and next movement feedback can look like additional instructions.
    They remain available to ordinary control. Never change a control turn,
    turn a withheld source into an attachment, or rewrite a user constraint.
    """
    qs=data.get("question_photos") or ()
    if not qs:
        return data
    ids=[q["image_id"] for q in qs]
    if (not robot.timing_scope or not robot.timing_scope.applies(data.get("authorized_task"),robot)
            or not 1<=len(qs)<=4 or len(set(ids))!=len(ids) or set(ids)!=set(shown)
            or len(set(q["view"] for q in qs))!=len(qs)
            or shown_ids(data)!=ids):
        raise ValueError("Unverified question attachments")
    for pic,q in zip(ids,qs):
        source=shown[pic]
        if (source.get("key")!=q["view"] or source.get("epoch")!=robot.epoch
                or not robot.ledger.permits(q["view"]) or not source.get("sha256")):
            raise ValueError("Missing, expired or unreleased photograph")
    geometry=data["geometry"]
    if geometry.get("station") not in robot.flight.goals:
        raise ValueError("Unregistered location in the request")
    # Positions in the historical image list remain capture positions.
    # Use the position captured at assembly. A service emulator can
    # consume this immutable packet after the robot has already moved.
    live={k:geometry[k] for k in ("station","position","yaw")}
    def marked(v):
        raw=shown.get(v["image_id"])
        if raw is None:
            return v
        keys=(("capture_ros","ros_stamp"),("position","position"),("yaw","yaw"),("view","key"))
        if any(k in v and v[k]!=raw.get(src) for k,src in keys):
            raise ValueError("Inconsistent view metadata")
        return dict(v,view=raw["key"])
    out=dict(data,geometry=live,last_tool_feedback="",
             recent_images=[marked(v) for v in data.get("recent_images",[])],
             view_history=[marked(v) for v in data.get("view_history",[])])
    out.pop("memory",None)
    # The camera may legitimately be asked to read a picture at a
    # different station (including a baseline's recheck).
    current=out.get("current_image_id")
    if current and shown[current]["key"]!=geometry["station"]:
        witnesses=[v for v in out["view_history"] if v["image_id"]==current]
        if len(witnesses)!=1:
            raise ValueError("Ambiguous last image")
        out.pop("current_image_id")
        out["recent_images"].extend(witnesses)
    if shown_ids(out)!=ids:
        raise ValueError("Question order changed")
    return out
