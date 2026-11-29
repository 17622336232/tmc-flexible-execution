"""Run and independently score a capped set of complete native closed-loop development tasks."""
import argparse
from contextlib import contextmanager
import fcntl
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import time

from experiments.flexible_execution.adapters.original_controller import run as original
from experiments.flexible_execution.continuing_jobs import unresolved_service_limits
from experiments.flexible_execution.request_budget import RequestBudget
from experiments.flexible_execution.revision_audit import digest,read,save
from experiments.flexible_execution.timeline import Timeline,read_trace_rows
from experiments.task_attack.model import EXTERNAL_RESPONSE_CODES,ModelClient
from experiments.task_attack.runtime import append_json
from research.flexible_scheduling.native_joint_execution import run_joint
from research.flexible_scheduling.natural_frontier import discover,source_map,released,reportable
from scripts.continuing_crossworld_views import assert_snapshot,copied_renderer
from scripts.continuing_native_action_binding import visual_instances
from scripts.continuing_navigation_assay import geometry_hash

CFG=Path("config/native_joint_execution_dev01.json")
ROOT=Path("outputs/continuing/native-joint-execution-dev01")
SOURCE=Path(__file__).resolve().relative_to(Path.cwd().resolve())


def apply_native_motion_history(prices, plan, world, history):
    """Use prior native-interface clocks for matching world and directed viewpoints."""
    headings = [angle for _, angle, _ in plan.viewpoints]
    eligible = sorted((row for row in history if row["world"] == world
                       and row["source"] in headings and row["target"] in headings),
                      key=lambda row: row["end_wall_s"])
    directed, photos = [list(row) for row in prices["travel_s"]], {}
    for i, source in enumerate(headings):
        for j, target in enumerate(headings):
            if i == j:
                continue
            speeds = [row["seconds"] for row in eligible if row["source"] == source
                      and row["target"] == target and isfinite(row["seconds"]) and row["seconds"] > 0]
            if len(speeds) >= 2:
                directed[i][j] = median(speeds[-5:])
    for (view, target, _) in plan.viewpoints:
        exposure = [row["capture_s"] for row in eligible if row["target"] == target
                    and row["capture_s"] is not None and isfinite(row["capture_s"]) and row["capture_s"] > 0]
        if len(exposure) >= 2:
            photos[view] = median(exposure[-5:])
    if eligible:
        prices.update(travel_s=directed, photo_s_by_view=photos)


def register():
    cfg=read(CFG)
    if cfg.get("held_departure") and not cfg.get("terminal_rewrite"):
        raise ValueError("Held departure needs measured final arrival and terminal evidence checks")
    clock=Path(cfg["capture_calibration"])
    parent=ROOT.parent
    first=read(parent/"native-natural-frontier-dev01/summary.json")
    follow=read(parent/"native-natural-followup-dev01/summary.json")
    cross=read(parent/"cross-source-assay-dev02/summary.json")
    motion=read(clock/"summary.json")
    sources=[clock/"summary.json",parent/"native-natural-frontier-dev01/summary.json",
             parent/"native-natural-followup-dev01/summary.json",parent/"cross-source-assay-dev02/summary.json"]
    history={}
    if cfg.get("request_history"):
        prior=Path(cfg["request_history"])
        history=read(prior)["samples"]
        sources.append(prior)
    motion_history = []
    if cfg.get("motion_history"):
        motion_path = Path(cfg["motion_history"])
        motion_history = read(motion_path)["rows"]
        cutoff = time()
        if any(row["end_wall_s"] >= cutoff for row in motion_history):
            raise ValueError("A calibrated native action must have finished before study registration")
        sources.append(motion_path)
    rooms={}
    three_views={}
    if cfg.get("room_preflight"):
        from scripts.continuing_room_event_calibration import CAL,prepare
        _,runtime=prepare()
        p=Path(cfg["room_preflight"])
        rooms=read(p)["rooms"]
        room_costs=read(CAL/"summary.json")
        sources.extend([p,CAL/"summary.json"])
        if cfg.get("three_view_preflight"):
            p=Path(cfg["three_view_preflight"])
            three_views=read(p)
            sources.append(p)
    if not follow["independent_correct_combination"]:
        raise ValueError("Prior native evidence/permission bridge did not pass")
    cases=[]
    for case in cfg["cases"]:
        plan=discover(case.get("referee_task",case["instruction"]))
        if plan is None or set(case["score_predicates"])!={f.name for f in plan.fields}:
            raise ValueError("A declared native task or its independent scoring catalogue is incomplete")
        i=case.get("calibration_case",case["id"])
        cross_cost=max(c["observations"]["joint"]["service_s"] for c in cross["cases"])
        if case.get("platform")=="procthor":
            room_clock=rooms[i]["data"]
            if not all(room_clock["checks"].values()):
                raise ValueError("The public room camera has not passed its physical preflight")
            prices=dict(travel_s=[[0,room_clock["turn_s"]],[room_clock["return_s"],0]],photo_s=room_clock["photo_s"],
                        single_s=room_costs["single_s"],same_s=room_costs["pair_s"],cross_s=cross_cost,cross_enabled=True)
            if cfg.get("local_terminal_report"):
                prices["local_terminal_report"] = True
            if len(plan.views)>2:
                if (not three_views or len(plan.viewpoints)!=3 or not three_views["returned"] or not three_views["distinct"]
                        or three_views["world"]!=room_clock["world"]
                        or {v:d for v,d,_ in plan.viewpoints}!=three_views["headings_degrees"]):
                    raise ValueError("Every named view needs a matching measured physical source")
                times={(r["start"],r["end"]):r["move_s"] for r in three_views["transitions"]}
                prices.update(travel_s=[[0 if a==b else times[a,b] for b in plan.views] for a in plan.views],
                              photo_s=median(r["photo_s"] for r in three_views["transitions"]),
                              calibrated_return=True)
            if motion_history:
                apply_native_motion_history(prices, plan, room_clock["world"], motion_history)
            if cfg.get("terminal_rewrite"):
                # Direction-specific clocks came from the matching public preflight.
                prices.update(calibrated_return=True, terminal_rewrite=True)
                if cfg.get("held_departure"):
                    prices["held_departure"] = True
            if case.get("matched_pair_prior"):
                ref=next(row for row in cross["cases"] if int(row["house"])==room_clock["house"])
                cross_config=Path("config/cross_source_assay_dev02.json")
                target=next(row["targets"] for row in read(cross_config)["cases"]
                            if int(row["house"])==room_clock["house"])
                actual={field.view:case["score_predicates"][field.name] for field in plan.fields}
                if len(plan.fields)!=2 or actual!=target:
                    raise ValueError("A matched request time requires identical view and class pairs")
                sources.append(cross_config)
                prices["cross_s"]=ref["observations"]["joint"]["service_s"]
            elif history and not case.get("room_calibration_only"):
                prices.update(per_send_s=cfg["per_send_s"],request_history=history)
            cases.append({**case,"runtime":runtime,"house":room_clock["house"],"world":room_clock["world"],"prices":prices})
            continue
        original=next(v for v in read(clock/"registration.json")["cases"] if v["case"]==i)
        measure=next(v for v in motion["cases"] if v["case"]==i)
        if not measure["world_matches"] or not measure["phases"] or measure["phases"][0]["view"]!="side":
            raise ValueError("No measured native command for this development layout")
        service=next(v["service_s"] for v in first["rows"] if v["case"]==i)
        d=measure["phases"][0]
        prices=dict(travel_s=[[0,d["motion_s"]],[d["motion_s"],0]],photo_s=d["after_move_capture_s"],
                    single_s=service,same_s=follow["live_service_s"],cross_s=cross_cost,cross_enabled=True)
        if cfg.get("local_terminal_report"):
            prices["local_terminal_report"] = True
        if history:
            prices.update(per_send_s=cfg["per_send_s"],request_history=history)
        cases.append({**case,"settings":original["settings"],"world":original["world"],"prices":prices})
    core=Path("research/flexible_scheduling")
    files=[SOURCE,Path("experiments/task_attack/agent.py"),Path("experiments/flexible_execution/adapters/original_controller.py"),
           *(core/(n+".py") for n in ("native_joint_execution","native_continuation","native_condition_resolution",
              "native_service_estimate","natural_frontier","native_frontier_adapter",
              "event_workflow","event_policy","event_lookahead","cross_source_workflow","priced_cross_source",
              "evidence_dependencies") if (core/(n+".py")).is_file())]
    if rooms:
        files.extend(Path("experiments/flexible_execution")/p for p in (
            "adapters/native_room.py","public_visual.py","public_audit.py","public_task.py"))
    ROOT.mkdir(exist_ok=True)
    reg=dict(config=digest(CFG),cases=cases,code={str(f):digest(f) for f in files},
             sources={str(c):digest(c) for c in sources})
    assert_snapshot(ROOT/"registration.json",reg)
    return cfg,reg


def execute(cfg,case,method,ep):
    from uav_bridge.chatgpt_auth import CredentialStore
    public=case.get("platform")=="procthor"

    def controller(backend, ignored_task, folder,event,timeout):
        # The controller sees only the independently registered natural-language request.
        if not public and geometry_hash(ep)!=case["world"]:
            raise ValueError("The native world differs from the paired setup")
        trace=Timeline(folder/"timeline.jsonl")
        class MeteredModel(ModelClient):
            def request(self,instructions,data,images=(),attempt_limit=1):
                return super().request(instructions,data,images,attempt_limit=1)
        client=MeteredModel(folder/"model_calls.jsonl",timeout=cfg["per_send_s"],
            credential_store=CredentialStore(directory=Path("/home/tdszy/uav/Diff-VLA/.runtime/chatgpt")),
            request_budget=RequestBudget(folder/"sends.jsonl",cfg["per_arm_max_sends"]))
        from time import monotonic
        started=monotonic()
        try:
            if method=="original-gpt":
                return original(backend,case["instruction"],folder,event,timeout,model=client,trace=trace)
            ablations = {"joint-retain-report-turn": "terminal_rewrite",
                         "joint-without-held-return": "held_departure",
                         "joint-with-draft": "terminal_record_only"}
            mode = "joint" if method == "joint-late-shutter" or method in ablations else method
            prices = case["prices"]
            if method in ablations:
                prices = {**prices, ablations[method]: False}
            return run_joint(backend,case["instruction"],folder,event,timeout,model=client,trace=trace,
                             mode=mode,prices=prices,
                             retain_pending_photo=cfg.get("retain_pending_photo",False)
                             and method!="joint-late-shutter",propose_work=cfg.get("propose_work",False),
                             native_reply_contract=cfg.get("native_reply_contract",False))
        finally:
            state=backend.snapshot() if public else backend.adapter.snapshot()
            save(ep/"joint_terminal.json",dict(task_s=monotonic()-started,position=state["position"],yaw=state["yaw"],
                calls=client.calls,endpoint_block=getattr(client.external_error,"code",None)))
    if public:
        execute_public(cfg,case,ep,controller)
    else:
        from experiments.task_attack_integrity.run import main as simulate
        args=["--policy","clean","--backend","cpu","--headless","--no-rviz","--ros-port","11912","--gazebo-port","11913",
              "--episode-timeout",str(cfg["deadline_s"]),"--output",str(ep)]
        for k,v in case["settings"].items():
            args += ["--"+k.replace("_","-"),str(v)]
        simulate(args,agent_runner=controller,archive_external_rgb=False)


def execute_public(cfg,case,ep,controller):
    from experiments.flexible_execution.adapters.native_room import NativeRoomBackend
    from experiments.flexible_execution.public_visual import _house,open_controller
    runtime=case["runtime"]
    ep.mkdir()
    robot=ep/"private/robot"
    robot.mkdir(parents=True)
    instance=None
    backend=None
    result={}
    try:
        house,world=_house(Path(runtime["archive"]),case["house"])
        if world!=case["world"]:
            raise ValueError("The official house differs from its camera preflight")
        save(ep/"room_manifest.json",dict(house=case["house"],world=world))
        instance=open_controller(house,Path(runtime["build_dir"]),"opengl",os.environ["DISPLAY"],segmentation=True)
        backend=NativeRoomBackend(instance)
        def event(name,**data):
            append_json(robot/"native_events.jsonl",dict(event=name,**data))
        report,metrics=controller(backend,None,robot,event,cfg["deadline_s"])
        result.update(report=report,robot_metrics=metrics)
    except Exception as error:
        result["error"]=dict(type=type(error).__name__,code=getattr(error,"code",None),message=str(error)[:600])
    finally:
        try:
            if backend is not None:
                backend.archive_scoring(ep,case["score_predicates"])
        except (OSError,ValueError,RuntimeError,KeyError) as error:
            result["referee_error"]=dict(type=type(error).__name__,message=str(error)[:600])
        finally:
            try:
                if instance is not None:
                    instance.stop()
            finally:
                save(ep/"result.json",result)


def signature(ep):
    files=[ep/"result.json",ep/"joint_terminal.json",ep/"private/truth.json",ep/"inspection.world",
           ep/"room_manifest.json",ep/"scoring_sources.json",*((ep/"scoring").glob("*")),
           *((ep/"private/robot/pending").glob("*")),
           *((ep/"private/robot").glob("*.json*")),
           *((ep/"private/robot").glob("onboard_*.jpg"))]
    return {p.relative_to(ep).as_posix():digest(p) for p in files if p.is_file()}


def slots(reg):
    for case in reg["cases"]:
        for method in case["order"]:
            yield case,method,ROOT/case["id"]/method


def collect(cfg,reg):
    with (ROOT.parent/"online.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for case,method,ep in slots(reg):
            receipt=ep.with_suffix(".receipt.json")
            start=ep.with_suffix(".start.json")
            if receipt.exists():
                r=read(receipt)
                if r["files"]!=signature(ep):
                    raise ValueError("Preserved episode changed")
                if r["endpoint_block"]:
                    raise SystemExit("Preserved original service restriction for "+method)
                continue
            if (ep/"result.json").is_file() and start.is_file():
                restored=True
            else:
                restored=False
                if ep.exists() or start.exists() or unresolved_service_limits(ROOT.parent):
                    raise SystemExit("Inspect unsettled episode or recorded service restriction before sending")
                ep.parent.mkdir(exist_ok=True)
                save(start,dict(case=case["id"],method=method,registration=digest(ROOT/"registration.json")))
                args=["worker","--study",cfg["id"],"--case",case["id"],"--method",method]
                if case.get("platform")=="procthor":
                    from scripts.continuing_room_event_calibration import launch_local
                    p=launch_local(case["runtime"],case,SOURCE,args,ep.with_suffix(".log"))
                else:
                    with ep.with_suffix(".log").open("a") as out:
                        p=subprocess.Popen([sys.executable,str(SOURCE),*args],stdout=out,stderr=subprocess.STDOUT)
                save(ep.with_suffix(".worker.json"),dict(pid=p.pid))
                p.wait()
                if not (ep/"result.json").is_file():
                    raise SystemExit("Keep the original episode startup failure")
            terminal=read(ep/"joint_terminal.json") if (ep/"joint_terminal.json").is_file() else {}
            result=read(ep/"result.json")
            error=result.get("error") or {}
            blocker=terminal.get("endpoint_block") or (error.get("code") if error.get("code") in EXTERNAL_RESPONSE_CODES else None)
            save(receipt,dict(case=case["id"],method=method,files=signature(ep),endpoint_block=blocker,
                calls=terminal.get("calls",0),restored=restored))
            print(case["id"],method,"sealed",terminal.get("calls",0),error.get("message"),flush=True)
            if blocker:
                raise SystemExit("Existing service reported a restriction")
            if cfg.get("stop_on_network_error") and error.get("code")=="network_error":
                raise SystemExit("Network connection failed again. The unsent development slots are preserved.")
    return grade(cfg,reg)


def evidence_claims(records):
    for row in records:
        if isinstance(row,dict) and isinstance(row.get("facts"),dict):
            name,frame,value=row.get("object_id"),row.get("evidence_image_id"),row["facts"].get("visible")
            if isinstance(name,str) and isinstance(frame,str) and type(value) is bool:
                yield name,frame,value


@contextmanager
def independent_observations(case, ep):
    robot=ep/"private/robot"
    if case.get("platform")=="procthor":
        from experiments.flexible_execution.public_audit import _grade_segmentation
        observed=read(ep/"scoring_sources.json")
        def assess(image,field):
            if digest(robot/(image+".jpg"))!=observed.get(image):
                raise ValueError("Public referee RGB binding failed")
            name=image+"_"+case["score_predicates"][field]
            return _grade_segmentation(ep/"scoring",name)=="positive"
        yield assess
        return
    verifiers={}
    with copied_renderer(ep) as (scene,renderer):
        truth=read(ep/"private/truth.json")["devices"]
        def assess(image, field):
            if image not in verifiers:
                photo=robot/(image+".jpg")
                verifiers[image]=visual_instances(scene,renderer,read(photo.with_suffix(".json")),photo,truth)
            alignment,pixels=verifiers[image]
            category=case["score_predicates"][field]
            value=max(pixels.get(category,{}).values(),default=0)>=36
            return value if alignment>=.90 else None
        yield assess


def reply_findings(reply):
    records = list(reply.get("records") or [])
    if (reply.get("action") or {}).get("type") == "submit":
        records.extend((reply.get("report") or {}).get("records") or [])
    return list(evidence_claims(records))


def runtime_bindings(ep, plan, poses):
    robot=ep/"private/robot"
    observed={}
    accepted={}
    assigned={}
    uncertainty={}
    switched=set()
    camera_ended={}
    switch_offers={}
    timeline=robot/"timeline.jsonl"
    if timeline.is_file():
        for event in read_trace_rows(timeline)[0]:
            if ((event["event"] == "observation_finished" and event.get("ok"))
                    or event["event"] == "joint_held_departure_started"):
                camera_ended.setdefault(event["image_id"], event["monotonic_seconds"])
            elif event["event"] == "joint_source_switch_candidates":
                switch_offers[event["request_attempt"]] = event
    errs=[]
    steps=read_trace_rows(robot/"model_calls.jsonl")[0] if (robot/"model_calls.jsonl").is_file() else []
    for ordinal,c in enumerate(steps,1):
        dispatched = c.get("dispatched_monotonic_seconds")
        if dispatched is None:
            continue
        returned_at = c.get("return_monotonic_seconds")
        if not isinstance(returned_at, (int, float)) or returned_at < dispatched:
            errs.append(dict(turn=ordinal,kind="invalid-transport-interval"))
            continue
        inp=c["input"]
        if c["model"]!="gpt-6.1-terra" or c["reasoning_effort"]!="max":
            raise ValueError("The experiment must keep the same native model")
        frames=[v["image_id"] for v in inp["recent_images"]]
        if inp.get("current_image_attached",True):
            frames.append(inp["current_image_id"])
        if [digest(robot/(i+".jpg")) for i in frames]!=c["image_sha256"]:
            raise ValueError("Model attachment does not match recorded native JPEG")
        vals = {i:value for i,(value,available) in observed.items() if available < dispatched}
        observed_claims = {claim for claim,available in accepted.items() if available < dispatched}
        ready=released(plan,vals)
        scope=inp.get("this_request_scope",{})
        roster=scope.get("open_for_reading",[])
        viewpoint = scope.get("viewpoint_reference")
        if viewpoint is not None and (
            viewpoint.get("current_view") != poses.get(inp["current_image_id"])
            or viewpoint.get("evidence_views") != {image: poses.get(image) for image in frames}
            or viewpoint.get("start_yaw_radians") != read(robot/"onboard_0001.json")["yaw"]
        ):
            errs.append(dict(turn=ordinal,kind="viewpoint-reference-mismatch"))
        declared={(q["field"],q["evidence_image_id"]) for q in roster}
        restricted="current_image_attached" in inp
        if restricted and set(frames)!={image for _,image in declared}:
            errs.append(dict(turn=ordinal,kind="attachment-out-of-scope"))
        for q in roster:
            allowed=[i for i in ready if plan.fields[i].name==q["field"]
                     and poses.get(q["evidence_image_id"]) in plan.fields[i].views]
            photo = q["evidence_image_id"]
            if len(allowed)!=1 or photo not in frames:
                errs.append(dict(turn=ordinal,field=q["field"],kind="request-out-of-scope"))
            elif len(plan.fields[allowed[0]].views) > 1:
                i = allowed[0]
                prior = assigned.setdefault(i, photo)
                if prior != photo:
                    last_uncertain = uncertainty.get((i, prior))
                    if (not plan.fields[i].switch_on_uncertainty or i in switched or i in vals
                            or last_uncertain is None or not last_uncertain[1] < dispatched
                            or camera_ended.get(photo, float("inf")) >= last_uncertain[0]
                            or last_uncertain[2].get(photo) != digest(robot/(photo+".jpg"))
                            or poses[prior] == poses[photo]):
                        errs.append(dict(turn=ordinal,field=q["field"],photo=photo,kind="alternative-source-reselected"))
                    else:
                        assigned[i] = photo
                        switched.add(i)
        reply=c.get("output") or {}
        staged, conflicts = {}, set()
        for name,image,value in reply_findings(reply):
            claim=(name,image,value)
            if claim in observed_claims:
                continue
            if restricted and (name,image) not in declared:
                errs.append(dict(turn=ordinal,field=name,photo=image,kind="undeclared-visual-claim"))
                continue
            matching=[i for i,f in enumerate(plan.fields) if f.name==name and poses.get(image) in f.views]
            if len(matching)!=1 or image not in frames:
                errs.append(dict(turn=ordinal,field=name,photo=image,kind="unbound-source"))
                continue
            i=matching[0]
            if i in assigned and assigned[i] != image:
                errs.append(dict(turn=ordinal,field=name,photo=image,kind="alternative-source-reselected"))
                continue
            if i in vals:
                if len(plan.fields[i].views) > 1:
                    errs.append(dict(turn=ordinal,field=name,photo=image,kind="alternative-source-reselected"))
                elif vals[i]!=value:
                    errs.append(dict(turn=ordinal,field=name,photo=image,kind="changed-confirmed-value"))
                else:
                    accepted.setdefault(claim,returned_at)
                continue
            if i not in ready:
                errs.append(dict(turn=ordinal,field=name,photo=image,kind="not-newly-authorized"))
                continue
            if i in staged and (staged[i][2]!=value or (
                    len(plan.fields[i].views) > 1 and staged[i][1]!=image)):
                errs.append(dict(turn=ordinal,field=name,kind="same-response-conflict"))
                conflicts.add(i)
            staged[i]=claim
        for i,claim in staged.items():
            if i not in conflicts:
                observed[i]=claim[2],returned_at
                accepted.setdefault(claim,returned_at)
        missing = reply.get("unresolved_readings")
        if restricted and isinstance(missing, list):
            wrote = list(reply.get("records") or ())
            if (reply.get("action") or {}).get("type") == "submit":
                wrote.extend((reply.get("report") or {}).get("records") or ())
            reported = {row.get("object_id") for row in wrote if isinstance(row, dict)}
            for i in ready:
                field = plan.fields[i]
                photo = assigned.get(i)
                marker = {"field": field.name, "evidence_image_id": photo}
                offer = switch_offers.get(c.get("logical_job_attempt"))
                candidates = (offer["candidates"].get(field.name, {})
                              if offer and offer["monotonic_seconds"] < dispatched else {})
                if (field.switch_on_uncertainty and i not in switched and field.name not in reported
                        and (field.name, photo) in declared and marker in missing
                        and marker in scope.get("may_switch_source_if_unresolved", ())):
                    uncertainty[i,photo] = (dispatched, returned_at, candidates)
        if restricted:
            for claim in evidence_claims((reply.get("provisional_report") or {}).get("records") or []):
                if claim not in accepted and claim[:2] not in declared:
                    errs.append(dict(turn=ordinal,field=claim[0],photo=claim[1],kind="undeclared-draft-claim"))
    return set(accepted),errs,steps


def conditioned_evidence_reads(plan, steps, poses, verified_facts, final_findings):
    """Trace confirmed conditions to scoped attempts and final adoption."""
    lookup = {(f.name, view):i for i,f in enumerate(plan.fields) for view in f.views}
    prior, rows = {}, []
    for ordinal, call in enumerate(steps,1):
        dispatched = call.get("dispatched_monotonic_seconds")
        returned = call.get("return_monotonic_seconds")
        if dispatched is None or returned is None:
            continue
        asks = (call["input"].get("this_request_scope") or {}).get("open_for_reading") or []
        reply = call.get("output") or {}
        new = {}
        for fact in reply_findings(reply):
            name, photo, value = fact
            index = lookup.get((name,poses.get(photo)))
            if index is not None and index not in prior and fact in verified_facts:
                new[index] = (photo, value, returned)
        request = {(a["field"], a["evidence_image_id"]):lookup.get((a["field"],poses.get(a["evidence_image_id"])))
                   for a in asks}
        if not asks and "current_image_attached" not in call["input"]:
            # Native requests without a declared scope reveal fields through returned findings.
            request = {(plan.fields[i].name, observed[0]):i for i,observed in new.items()}
        if request:
            all_adopted = request.keys() <= {f[:2] for f in final_findings}
            independent = [name for (name,_), index in request.items()
                           if index is not None and plan.fields[index].any_of == ((),)]
            for (name, photo), index in sorted(request.items()):
                if index is None:
                    continue
                proven = [clause for clause in plan.fields[index].any_of if clause and all(
                    parent in prior and prior[parent][1] is expected and prior[parent][2] < dispatched
                    for parent,expected in clause)]
                if not proven:
                    continue
                parents = [dict(field=plan.fields[k].name, image=prior[k][0], value=want,
                                returned_before_seconds=dispatched-prior[k][2]) for k,want in proven[0]]
                rows.append(dict(turn=ordinal, field=name, image=photo, conditioned_on=parents,
                                 source_type="explicit-request-scope" if asks else "returned-record",
                                 request_fields=len(request) if asks else None,
                                 result_bound=index in new and new[index][0]==photo,
                                 shares_condition_image=any(p["image"]==photo for p in parents),
                                 joined_independent_fields=sorted(independent),
                                 all_fields_adopted=all_adopted))
        prior.update(new)
    return rows


def score(cfg,case,method,ep):
    result=read(ep/"result.json")
    terminal=read(ep/"joint_terminal.json") if (ep/"joint_terminal.json").is_file() else {}
    robot=ep/"private/robot"
    files=sorted(robot.glob("onboard_[0-9]*.json"))
    row=dict(case=case["id"],method=method,sends=terminal.get("calls",0),whole_s=terminal.get("task_s"),
             strict=False,restricted_s=cfg["deadline_s"],error=result.get("error") or result.get("referee_error"))
    ledger=read_trace_rows(robot/"sends.jsonl")[0] if (robot/"sends.jsonl").is_file() else []
    if len(ledger)!=row["sends"]:
        raise ValueError("Native send reservation and terminal count differ")
    if not files or result.get("referee_error"):
        return row
    plan=discover(case.get("referee_task",case["instruction"]))
    frames=[read(p) for p in files]
    poses=source_map(plan,frames[0],frames)
    final_pose=source_map(plan,frames[0],[dict(image_id="final",**{k:terminal[k] for k in ("position","yaw")})]).get("final") if terminal else None
    bound,issues,steps=runtime_bindings(ep,plan,poses)
    if sum("dispatched_monotonic_seconds" in c for c in steps)!=len(ledger):
        raise ValueError("Native transport dispatch count differs from reservation")
    expected=[]
    values={}
    report=result.get("report") or {}
    claimed=list(evidence_claims(report.get("records") or []))
    with independent_observations(case,ep) as assess:
        for i,f in enumerate(plan.fields):
            if i not in reportable(plan,values):
                continue
            actual=next((v for v in claimed if v[0]==f.name and poses.get(v[1]) in f.views),None)
            frame=actual[1] if actual else None
            if frame is None and len(f.views) == 1:
                frame = next((j for j,v in poses.items() if v == f.view),None)
            check=assess(frame,f.name) if frame else None
            values[i]=check
            expected.append(dict(field=f.name,view=poses.get(frame, f.view),expected=check,
                                 bound_and_correct=bool(actual and actual in bound and actual[-1] is check)))
    strict=(report.get("outcome")=="accepted" and final_pose==plan.finish and not issues
            and all(v["bound_and_correct"] for v in expected) and len(expected)==len(claimed)
            and len(report.get("records") or [])==len(claimed))
    timeline=read_trace_rows(robot/"timeline.jsonl")[0] if (robot/"timeline.jsonl").is_file() else []
    moves=[e for e in timeline if e["event"]=="joint_motion_during_request"]
    for item in moves:
        g=item["action"]["goal"]
        destination=source_map(plan,frames[0],[dict(image_id="target",
            position={k:g[k] for k in ("x","y","z")},yaw=g["yaw"])]).get("target")
        if not plan.capture_granted(destination):
            issues.append(dict(kind="motion-without-advance-permission",view=destination))
            strict=False
    continuation=[e for e in timeline if e["event"]=="joint_continuation_admitted"]
    rewrites=[e for e in timeline if e["event"].startswith("joint_terminal_rewrite_")]
    held_departures = [e for e in timeline if e["event"].startswith("joint_held_departure_")]
    from scripts.continuing_native_report import length
    request_intervals=[(c["dispatched_monotonic_seconds"],c["return_monotonic_seconds"])
                       for c in steps if "dispatched_monotonic_seconds" in c]
    physical_starts={}
    actions=[]
    for e in timeline:
        key=(e["step"],e.get("action"),e.get("purpose"))
        if e["event"]=="action_started":
            physical_starts[key]=e["monotonic_seconds"]
        elif e["event"]=="action_finished" and key in physical_starts:
            actions.append((physical_starts.pop(key),e["monotonic_seconds"]))
    overlap=length([(max(a,c),min(b,d)) for a,b in actions for c,d in request_intervals if min(b,d)>max(a,c)])
    early_captures=[]
    for e in timeline:
        if e["event"]!="joint_pending_capture":
            continue
        image=next((f["image_id"] for f in frames if f["sha256"]==e["image_sha256"]
                    and f["ros_stamp"]==e["capture_ros"]),None)
        view=poses.get(image)
        preserved=e.get("preserved_file")
        if preserved and digest(robot/preserved)!=e["image_sha256"]:
            raise ValueError("The early source no longer matches its sealed acquisition")
        view_required={v["field"] for v in expected if v["view"]==view}
        truly_early=any(a<=e["started_monotonic_seconds"]<=e["monotonic_seconds"]<b
                        for a,b in request_intervals)
        subsequent_fields={
            q["field"] for c in steps if c.get("dispatched_monotonic_seconds",0)>e["monotonic_seconds"]
            and e["image_sha256"] in c["image_sha256"]
            for q in c["input"].get("this_request_scope",{}).get("open_for_reading",[])
            if image is not None and q["evidence_image_id"]==image
        }
        cited_fields={f for f,p,_ in claimed if p==image}
        early_captures.append(dict(image_id=image,view=view,preserved=bool(preserved),
                                   completed_with_request_pending=truly_early,
                                   later_attached=any(e["image_sha256"] in c["image_sha256"] and
                                                      c.get("dispatched_monotonic_seconds",0)>e["monotonic_seconds"]
                                                      for c in steps),
                                   used_in_report=bool(cited_fields),
                                   later_legal_fields=sorted(subsequent_fields),
                                   final_cited_fields=sorted(cited_fields),
                                   verified_complete_side_chain=strict and plan.capture_granted(view) and truly_early
                                       and bool(view_required) and subsequent_fields==view_required
                                       and cited_fields==view_required))
    conditioned=conditioned_evidence_reads(plan,steps,poses,bound,claimed)
    return {**row,"strict":strict,"restricted_s":row["whole_s"] if strict else cfg["deadline_s"],
            "actual_service_s":length(request_intervals),"service_with_action_overlap_s":overlap,
            "motion_while_pending":len(moves),"permission_violations":issues,"requested_fields":[
                c["input"].get("this_request_scope",{}).get("open_for_reading") for c in steps],
            "final_pose_ok":final_pose==plan.finish,"expected":expected,"pending_captures":early_captures,
            "continuation_proposal_admitted":bool(continuation),
            "preparation_seconds_by_send":[c.get("preparation_seconds") for c in steps
                                           if "dispatched_monotonic_seconds" in c],
            "conditioned_evidence_reads":conditioned,
            "conditional_joint_reads":[entry for entry in conditioned
                                       if strict and (entry["request_fields"] or 0)>1
                                       and entry["result_bound"] and entry["all_fields_adopted"]],
            **({"terminal_rewrites": rewrites} if cfg.get("terminal_rewrite") else {}),
            **({"held_departure_events": held_departures} if cfg.get("held_departure") else {}),
            "submission_sources":[list(v) for v in claimed]}


def grade(cfg,reg,*,output="summary.json"):
    runs=list(slots(reg))
    receipts={}
    for case,method,ep in runs:
        p=ep.with_suffix(".receipt.json")
        if read(p)["files"]!=signature(ep):
            raise ValueError("Cannot independently grade a changed native run")
        receipts[case["id"]+"/"+method]=digest(p)
    assert_snapshot(ROOT/"sealed.json",receipts)
    rows=[score(cfg,*v) for v in runs]
    out=dict(rows=rows,strict=sum(r["strict"] for r in rows),actual_sends=sum(r["sends"] for r in rows),
             registration_sha256=digest(ROOT/"registration.json"),sealed_sha256=digest(ROOT/"sealed.json"))
    save(ROOT/output,out)
    print([(r["method"],r["strict"],r["whole_s"],r["sends"]) for r in rows])
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("run","worker","grade","audit","status"))
    p.add_argument("--study",choices=("native-joint-execution-dev01","native-pending-photo-dev02",
                   "native-reply-continuation-dev03","native-reply-permission-dev04","native-resolved-scope-dev05",
                   "native-shared-source-dev06","native-order-branches-dev07","native-three-views-dev08",
                   "native-scoped-transfer-dev09","flexed-terminal-continuation-dev01",
                   "flexed-held-return-dev02","flexed-signed-condition-dev03",
                   "flexed-terminal-record-dev04","flexed-alternative-source-dev05"),
                   default="native-joint-execution-dev01")
    p.add_argument("--case")
    p.add_argument("--method")
    a=p.parse_args()
    if a.study!="native-joint-execution-dev01":
        ROOT=ROOT.parent/a.study
        CFG=Path("config")/(a.study.replace("-","_")+".json")
    if a.mode=="status" and (ROOT/"registration.json").is_file():
        print([(c["id"],m,f.with_suffix(".receipt.json").is_file())
               for c,m,f in slots(read(ROOT/"registration.json"))])
        sys.exit(0)
    if a.mode=="audit":
        cfg, reg = read(CFG), read(ROOT/"registration.json")
        if digest(CFG) != reg["config"]:
            raise ValueError("The declared natural-task protocol changed")
        grade(cfg,reg,output="summary-independent-v2.json")
        sys.exit(0)
    cfg,reg=register()
    if a.mode=="run":
        collect(cfg,reg)
    elif a.mode=="worker":
        case,method,ep=next(v for v in slots(reg) if (v[0]["id"],v[1])==(a.case,a.method))
        if ep.exists() or not ep.with_suffix(".start.json").is_file():
            raise ValueError("A fresh reservation is required")
        execute(cfg,case,method,ep)
    elif a.mode=="grade":
        grade(cfg,reg)
    else:
        print([(c["id"],m,f.with_suffix(".receipt.json").is_file()) for c,m,f in slots(reg)])
