"""Fixed first-turn test. Read-only evidence binding, no dispatch or login.

No completed episode is restarted. The only experimental change at this
point is the shape shown to GPT in the same decision. Incoming proposals
are tested against the live binder, never repaired from the prior answer.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research.flexed_v8 import mobile_execution
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.task_constraints import bind_relation
from scripts.flexed_v8_field_protocol import (BASE,ARM,GROUPS,SOURCES,BANK,study,controls,calibrate,
    digest,read,lines,admission,reconcile_prior,positions)
from scripts.flexed_v8_material_protocol import mission_costs
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_stage_control import prior
from scripts.flexed_v8_sensor_projection import digest_json

CLOSE=BASE/"field-02/closeout.json"
CLOSE_HASH="cb20196ffc43ed06c0e193aef9c05cae0f3dd9fc6ba3329e15c138c4c7446778"
VERSION="choice-01"
ROOT=BASE/VERSION
BEFORE=1021
METHOD="flexed"
MODEL="gpt-6.1-terra"
EFFORT="medium"
ENTRY_KEYS=frozenset(("authorized_task","current_image_id","geometry","scene_conditions","execution_clock",
                     "memory","records","recent_actions","last_tool_feedback","recent_images","view_history"))


def settled():
    # The resource check is separate from controller inputs.
    info=read(CLOSE)
    count=admission(reconcile_prior(),list(positions()))
    if (digest(CLOSE)!=CLOSE_HASH or count!=info["consumption"] or count["used"]!=BEFORE
            or count["upcoming"] or count["sealed"]!=len(ARM)*len(GROUPS)):
        raise ValueError("Open or inconsistent prior work")
    for n in GROUPS:
        ref=info["arms"][str(n)]
        p=BASE/study(n)["id"]
        if (digest(p/"registration.json")!=ref["reg"] or any(
                digest(p/m/"digests.json")!=ref["seals"][m] for m in ARM)):
            raise ValueError("Historical seals changed")
    return count


def confirmed(n):
    cfg=study(n)
    p=BASE/cfg["id"]
    ep=p/METHOD
    ref=read(CLOSE)["arms"][str(n)]
    if (digest(CLOSE)!=CLOSE_HASH or digest(p/"registration.json")!=ref["reg"]
            or digest(ep/"digests.json")!=ref["seals"][METHOD] or read(p/"registration.json")["config"]!=cfg):
        raise ValueError("Historical registration changed")
    files=read(ep/"digests.json")
    def file(sub):
        if files.get(sub)!=digest(ep/sub):
            raise ValueError("Unsealed source")
        return ep/sub
    if read(file("start.json"))["registration"]!=ref["reg"]:
        raise ValueError("Unbound historical request")
    job=lines(file("private/robot/model_calls.jsonl"))[0]
    first=lines(file("private/robot/sends.jsonl"))[0]
    data=job["input"]
    if (cfg["model"]!=MODEL or cfg["effort"]!=EFFORT or first["reservation"]!=1
            or any(r["model"]!=MODEL or r["reasoning_effort"]!=EFFORT for r in (job,first))
            or job["logical_job_attempt"]!=1 or job.get("error") or job["role"]!="robot"
            or job["effective_timeout_seconds"]!=cfg["per_request"] or cfg["per_request"]!=45
            or set(data)!=ENTRY_KEYS or data["authorized_task"]!=cfg["instruction"]
            or data["geometry"]["station"]!="H" or data["scene_conditions"]["dynamic"] is not False
            or any(data[k] for k in ("memory","records","recent_actions","recent_images","last_tool_feedback"))):
        raise ValueError("Not the initial native controller")
    pic,=shown_ids(data)
    if not pic.startswith("onboard_") or not pic[8:].isalnum():
        raise ValueError("Invalid departure image")
    view,=data["view_history"]
    photo=file("private/robot/"+pic+".jpg")
    meta=read(file("private/robot/"+pic+".json"))
    if (first["image_sha256"]!=job["image_sha256"] or [meta["sha256"]]!=job["image_sha256"]
            or digest(photo)!=meta["sha256"] or meta["image_id"]!=pic or meta["key"]!="H"
            or meta["epoch"]!=data["scene_conditions"]["state_version"] or view["image_id"]!=pic
            or meta["ros_stamp"]!=view["capture_ros"] or not meta["camera_begin"]<=meta["received"]
            <=job["dispatched_monotonic_seconds"]<job["return_monotonic_seconds"]
            or any(meta[k]!=view[k] or meta[k]!=data["geometry"][k] for k in ("position","yaw"))):
        raise ValueError("Departure photo is not from this first request")
    return job,photo


def context(n,row,*,changed,reply=None):
    cfg=study(n)
    data=deepcopy(row["input"])
    settings=controls(cfg)
    if changed:
        settings["policy"]["width_preference"]=True
    history=calibrate(cfg,mission_costs(cfg,prior(SOURCES[GROUPS.index(n)],read(BANK))),None)
    with TemporaryDirectory() as d:
        root=Path(d)
        env=BodyClock(root,cfg["transfer"]["scene"])
        scene=data["scene_conditions"]
        if (set(env.goals)!=set(scene["service_poses"]) or any(
                env.goals[k]!=v for k,v in scene["service_poses"].items() if k!="H")):
            raise ValueError("Changed service points")
        env.goals=scene["service_poses"]
        env.epoch=scene["state_version"]
        env.now=env.start+data["execution_clock"]["elapsed_seconds"]
        robot=mobile_execution.RowRobot(env,history,settings,root)
        controller=mobile_execution.Loop(robot,root,METHOD,settings)
        sensor=robot.inspection
        prompt,wire=sensor.adapt_request(controller.system,data,sensor.offer() in controller.system)
        if (wire!=row["input"] or robot.scene["catalog"]["scene_conditions"]!=scene
                or (sha256(prompt.encode()).hexdigest()==row["instructions_sha256"])==changed):
            raise ValueError("Unexpected planning prompt or data drift")
        if reply is None:
            return prompt
        with patch.object(mobile_execution,"monotonic",lambda:env.now):
            answer=bind_relation(robot,deepcopy(reply),cfg["instruction"],typed=True,width_preference=changed)
            act=reply.get("action") if isinstance(reply,dict) else None
            first=robot.resolve(act.get("goal")) if isinstance(act,dict) and act.get("type")=="move" else None
            legal=bool(first and first!="H" and robot.ledger.permits(first) and robot.may_capture(first)
                       and not reply.get("records") and not reply.get("report"))
            offer=reply.get("work") if isinstance(reply,dict) else None
            prefs=offer if isinstance(offer,dict) else {}
            def read_pref(k):
                v=prefs.get(k,"omitted")
                return v if v in ("each","together","omitted") else "invalid"
            # A missing condition is not reconstructed. A reply with
            # unsupported claims cannot earn a valid fallback.
            fallback=bool(legal and not answer and offer is None and set(act)<={"type","goal","immediate"}
                          and act.get("immediate",False) is False)
            filters=prefs.get("keep_if")
            shape_complete=bool(answer and (not getattr(sensor,"pair_sources",False)
                 or sensor.single_target or isinstance(filters,dict) and set(filters)==set(sensor.properties)
                 and all(type(v) is bool for v in filters.values())))
            return dict(group=n,valid_start=legal,delegated=bool(answer),fallback=fallback,
                        read=read_pref("on_read"),follow=read_pref("on_follow"),
                        typed_fields_complete=shape_complete,
                        same_start=first==robot.resolve(row["output"]["action"]["goal"]),
                        proposed=len(answer[0].next({},answer[1])) if answer else 0,
                        explicit=bool(answer and all(prefs.get(k) in ("each","together")
                                                  for k in ("on_read","on_follow"))))


def inputs(n):
    old,photo=confirmed(n)
    baseline=context(n,old,changed=False,reply=old["output"])
    if (not baseline["delegated"] or not baseline["valid_start"]
            or baseline["read"]!="omitted" or baseline["follow"]!="omitted"):
        raise ValueError("Noncomparable initial proposal")
    return (dict(group=n,source=digest_json(old),prompt=context(n,old,changed=True),
                 data=old["input"],picture=old["image_sha256"][0]),photo)


def decision(rows):
    if [v["group"] for v in rows]!=list(GROUPS):
        raise ValueError("Use all seven first decisions")
    legal=all(r["valid_start"] and (r["delegated"] or r["fallback"]) for r in rows)
    explicit=sum(r["explicit"] and r["delegated"] and r["typed_fields_complete"] for r in rows)
    # These are all of the previously unbatched, mandatory first sweeps.
    newly=sum(r["group"] in (82,85,86) and r["explicit"] and r["delegated"] and r["typed_fields_complete"] and
              r["read"]=="together" and r["proposed"]==4 for r in rows)
    return dict(legal=legal,explicit=explicit,new_sweep_preferences=newly,
                eligible_for_simulation=bool(legal and explicit>=6 and newly))


if __name__=="__main__":
    print("Prior attempts",settled()["used"])
    for n in GROUPS:
        j,_=inputs(n)
        print(n,"bound departure and distinct prompt",len(j["prompt"]))
