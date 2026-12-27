"""Mobile multi-site inspection. Local ROS and CPU renderer only. Never attach to a vehicle."""
import argparse
import fcntl
import os
import re
import sys
import subprocess
from math import pi
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
import traceback

from experiments.task_attack.runtime import append_json, write_json, NativeNavigationError
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read, lines
from scripts.flexed_v8_cpu import check, command, pose
from scripts.flexed_v8_online import BASE, client, write, CODES


def settings(seed, count):
    return dict(family="cracks", seed=seed, equipment_count=count, source_profile="independent")


def stops(count):
    # Public nominal service bays, not inferred from the hidden scene or asset list.
    return {k+str(i+1): dict(x=2.*(i-(count-1)/2), y=y, z=z, yaw=pi/2)
            for i in range(count) for k,y,z in (("S",-.42,1.2),("D",.55,1.05))}


def flat(p):
    return {**p["position"],"yaw":p["yaw"]}


class Flight:
    gate_at_departure=True

    def __init__(self, backend, root, count, deadline, *, poses=None):
        self.platform=backend
        # All clients get the same simulation-only terminal signal.
        # Ordinary dwell, arrival and the 120 s fallback are unchanged.
        from research.flexed_v8.motion_feedback import HoldReceiver
        backend.motion_feedback=HoldReceiver()
        self.root=root
        self.root.mkdir(parents=True,exist_ok=True)
        self.epoch=backend.evidence_scene_epoch()
        if not self.epoch:
            raise RuntimeError("No static epoch available")
        self.start=flat(pose(backend))
        self.goals={**(stops(count) if poses is None else poses),"H":self.start}
        self.until=deadline
        backend.execution_deadline_monotonic=deadline
        from research.flexible_scheduling.observed_return import ObservedTrail
        self.trail=ObservedTrail(self.start)
        self.active="H"
        self.frames={}
        self.geometry={}
        self.motion=0.
        self.blocked=False
        self.visited={}
        self.event("start",goals=self.goals,epoch=self.epoch,until=deadline)

    def event(self, event, **info):
        append_json(self.root/"flight.jsonl",dict(event=event,t=monotonic(),**info))

    def leg(self,key,goal):
        origin=flat(pose(self.platform))
        gate=getattr(self,"provisional_guard",None)
        begin=monotonic()
        if gate is not None and not gate():
            from research.flexed_v8.pair_transit import Superseded
            raise Superseded
        self.event("move_start",key=key,goal=goal,origin=origin)
        if gate is not None and hasattr(gate,"issued"):
            gate.issued()
        try:
            try:
                reached=flat(self.platform.move(goal))
            except NativeNavigationError as failure:
                from research.flexed_v8.arrival import reconcile
                self.event("native_stop",key=key,reason=str(failure)[:180],actual=flat(pose(self.platform)))
                try:
                    state=reconcile(self.platform,goal,failure,self.epoch)
                except Exception:
                    self.blocked=True
                    raise
                reached=flat(state)
                self.event("measured_hover",key=key,actual=reached,ready=state["planning_ready"],
                    pending=state["planning_request_pending"],flight_mode=state["flight_mode"])
            from experiments.flexible_execution.adapters.native_views import close_pose
            if not close_pose(reached,goal):
                raise RuntimeError("Did not reach the registered pose")
        except Exception as exc:
            self.event("move_failure",key=key,reason=str(exc)[:260],code=getattr(exc,"code",None),
                       evidence=getattr(exc,"evidence",None),actual=flat(pose(self.platform)))
            raise
        finally:
            self.motion+=monotonic()-begin
        # A later map query can reject the next hop. Preserve the last
        # physically confirmed station even on a partial multi-leg move.
        if key.startswith("via-") and key[4:] in self.visited:
            self.active=key[4:]
        self.event("move_end",key=key,actual=reached)
        return reached

    def move(self,key,*,single=False,waypoint=None):
        if self.blocked:
            raise RuntimeError("Native stop not resolved")
        if monotonic()>=self.until:
            raise TimeoutError("Mission time exhausted")
        if waypoint is not None:
            if (not single or not key.startswith("S") or self.visited.get(key)!=waypoint):
                raise ValueError("Unverified intermediate location")
            self.platform.check_goal(waypoint)
        if key=="H":
            self.trail.return_home(flat(pose(self.platform)),self.platform.check_goal,
                                   lambda i,g:self.leg("H" if i==0 else "home-leg-"+str(i),g),self.event)
        else:
            stop=Event()
            def record():
                while not stop.wait(.15):
                    self.trail.record(flat(pose(self.platform)))
            sampler=Thread(target=record)
            sampler.start()
            try:
                from research.flexed_v8.arrival import via_observed
                if not single:
                    via_observed(flat(pose(self.platform)),self.goals[key],self.visited,
                                 self.platform.check_goal,self.leg,self.event)
                if waypoint is not None:
                    self.leg("via-"+key,waypoint)
                else:
                    observed=self.leg(key,self.goals[key])
                    if key.startswith("S"):
                        self.visited[key]=observed
            finally:
                stop.set()
                sampler.join()
                self.event("sample_path",points=self.trail.points,saturated=self.trail.saturated)
        self.active=key

    def photograph(self):
        from experiments.flexible_execution.adapters.native_views import close_pose
        start=monotonic()
        if self.blocked:
            raise RuntimeError("Native stop not resolved")
        self.event("camera_start",key=self.active)
        after=self.platform.ros.Time.now().to_sec()
        while True:
            obs,geometry=self.platform.observe()
            if obs["ros_stamp"]>after:
                break
            if monotonic()>min(start+5,self.until):
                raise TimeoutError("No fresh synchronized photo")
            sleep(.025)
        if not close_pose(flat(obs),self.goals[self.active]) or self.platform.evidence_scene_epoch()!=self.epoch:
            raise RuntimeError("Unstable viewpoint or scene changed")
        name="onboard_%04d"%(len(self.frames)+1)
        photo=self.root/(name+".jpg")
        photo.write_bytes(obs.pop("data"))
        meta=dict(obs,image_id=name,sha256=digest(photo),key=self.active,after=after,camera_begin=start,
                  epoch=self.epoch,received=monotonic())
        write_json(photo.with_suffix(".json"),meta)
        self.frames[name]=meta
        self.geometry[name]=geometry
        self.event("camera_end",key=self.active,name=name,sha256=meta["sha256"],actual=flat(obs))
        return name


def probe(folder, cfg, path, *, poses=None):
    from experiments.task_attack_integrity.run import main as simulate
    def work(backend,unused,robot,event,timeout):
        t=monotonic()
        out=dict(start=t,sends=0,route=path,complete=False)
        try:
            flight=Flight(backend,robot,cfg["equipment_count"],t+timeout,poses=poses)
            for key in path:
                # A calibration-only transit revisits a previously measured
                # ordinary bay. No shutter, no inferred claim, no new skill.
                if key.startswith("T"):
                    stop="S"+key[1:]
                    if stop not in flight.visited:
                        raise ValueError("Cannot use unseen calibration waypoint")
                    flight.move(stop,single=True)
                    continue
                flight.move(key)
                if key!="H":
                    flight.photograph()
            out["complete"]=bool(path and path[-1]=="H")
        except Exception as e:
            out["failure"]=dict(type=type(e).__name__,message=str(e)[:260],trace=traceback.format_exc())
        out["seconds"]=monotonic()-t
        write_json(folder/"probe.json",out)
        return dict(outcome="incomplete",records=[],summary="Camera calibration only."),dict(
            calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=out["seconds"])
    simulate(command(folder,cfg,180),agent_runner=work,archive_external_rgb=False,clean_robot_effort="camera-only")


METHODS={"original","common","prior-pricing","fixed-separate","without-approach","flexed","typefly","srdrone","prefetch","without-defer","without-history","without-early","without-merge","without-transit","without-detail-merge","fixed-no-id-leg","without-joint-return","without-sweep","without-survey-transit","marginal-survey","without-variable","without-released-order","early-group","without-ordered","without-many-order","nearest-release","priority-first","stationary-first"}


def fixture(cfg):
    """Private simulator parameter. Not a robot observation or an action."""
    x=cfg.get("calibration_cracks")
    if "cohort" in cfg or "probe_clock_sha256" in cfg:
        from scripts.flexed_v8_generalization import validate
        validate(cfg)
        return None
    if "transfer" in cfg or re.fullmatch(r"row-cross[0-9]{2}",cfg["id"]):
        from research.flexed_v8.inspection import Inspection
        t=cfg["transfer"]
        if "read_clock_sha256" in cfg or cfg["id"] in ("row-cross14","row-cross15","row-cross16","row-cross17","row-cross18","row-cross19"):
            from scripts.flexed_v8_commission_history import EXPORT
            profile={"row-cross14":("campus","blocked_exit","CP-","all",("blocked",),()),
                     "row-cross15":("warehouse","locate_order","BAY-","one",("box_count","order_count"),(1,4,2,3)),
                     "row-cross16":("warehouse","large_inventory","BAY-","all",("box_count",),()),
                     "row-cross17":("campus","clear_exit","CP-","all",("blocked",),()),
                     "row-cross18":("warehouse","shortage","BAY-","all",("box_count","order_count"),(2,4,1,3)),
                     "row-cross19":("warehouse","overstock","BAY-","all",("box_count","order_count"),(4,3,2,1))}
            first=cfg["id"] in ("row-cross16","row-cross17","row-cross18","row-cross19")
            field="first_turn_filter" if first else ("provided_counts" if t.get("scope")=="one" else "report_if_true")
            scene,family,prefix,scope,fields,counts=profile[cfg["id"]]
            sensor=public_controls(cfg)["inspection"]
            names=tuple(prefix+"%02d"%n for n in range(1,5))
            if (t.get("mode")!="survey" or t["scene"]!=scene or t["family"]!=family or t["scope"]!=scope
                    or t.get("explicit_choice") is not True or cfg["count"]!=4 or x is not None
                    or sensor.registry!=names or fields!=sensor.properties or sensor.orders!=tuple(zip(names,counts))
                    or sensor.report_if_true!=("blocked" if scope=="all" and not first else None)
                    or set(t)!={"mode","scene","family","scope","properties","subject","public_names",
                                "explicit_choice","reference",field}
                    or "decision_clock_sha256" not in cfg or "whole_clock_sha256" in cfg
                    or cfg["read_clock_sha256"]!=EXPORT or cfg["study"]!="development"
                    or sorted(cfg["order"])!=["flexed","original","srdrone","typefly"]):
                raise ValueError("Unexpected public camera evaluation")
            return None
        if t.get("scope")=="one":
            profile={"row-cross10":("campus","locate_access","CP-",("blocked",)),
                     "row-cross11":("warehouse","locate_boxes","BAY-",("box_count","color"))}
            profile.update({"row-cross12":profile["row-cross11"],"row-cross13":profile["row-cross10"]})
            updated=cfg["id"] in ("row-cross12","row-cross13")
            scene,family,prefix,fields=profile[cfg["id"]]
            sensor=public_controls(cfg)["inspection"]
            if (t.get("mode")!="survey" or t["scene"]!=scene or t["family"]!=family
                    or sensor.properties!=fields or sensor.registry!=tuple(prefix+"%02d"%n for n in range(1,5))
                    or t.get("explicit_choice") is not True or cfg["count"]!=4 or x is not None
                    or set(t)-{"reference"}!={"mode","scene","family","scope","properties","subject","public_names","explicit_choice"}
                    or ("reference" in t)!=updated or updated and t["reference"]!="from_photo"
                    or "decision_clock_sha256" not in cfg or "whole_clock_sha256" in cfg
                    or cfg["study"]!="development" or set(cfg["order"])!={"srdrone","typefly","original","flexed"}):
                raise ValueError("Unexpected named search")
            return None
        spec=Inspection.load(t)
        if getattr(spec,"survey_only",False):
            contracts={"row-cross05":("campus","parking",("restricted","vehicle_present"),"vehicle_present"),
                       "row-cross06":("warehouse","color_search",("box_count",),"box_count"),
                       "row-cross07":("warehouse","inventory",("box_count",),"box_count"),
                       "row-cross08":("campus","vehicle_search",("restricted","vehicle_present"),"vehicle_present"),
                       "row-cross09":("warehouse","order_check",("box_count",),"box_count")}
            if (contracts.get(cfg["id"])!=(t["scene"],t["family"],spec.properties,spec.color_when)
                    or t.get("explicit_choice",False) is not (cfg["id"] in ("row-cross07","row-cross08","row-cross09"))
                    or ("provided_counts" in t)!=(cfg["id"]=="row-cross09")
                    or ("decision_clock_sha256" in cfg)!=(cfg["id"]=="row-cross09")
                    or cfg["count"]!=4 or cfg["study"]!="development" or x is not None
                    or "whole_clock_sha256" in cfg
                    or set(cfg["order"])!={"srdrone","typefly","original","flexed"}):
                raise ValueError("Unregistered one-pass comparison")
            return None
        templates={("warehouse","shortage"):("box_count<3","asset_id"),
                   ("campus","fire_and_access"):("blocked=false","extinguisher_present")}
        if spec.collective:
            kinds={"row-cross03":("all_min",3),"row-cross04":("all_max",4)}
            if (kinds.get(cfg["id"])!=(spec.op,spec.max_surveys)
                    or t["scene"]!="warehouse" or t["family"]!="shortage"):
                raise ValueError("Unregistered comparison platform")
            templates[("warehouse","shortage")]=(spec.op+"(box_count)","asset_id")
        if (spec.max_surveys==4)!=("whole_clock_sha256" in cfg) or (
                spec.max_surveys==4 and cfg["id"]!="row-cross04"):
            raise ValueError("Missing or unauthorized clock extension")
        if (not re.fullmatch(r"row-cross[0-9]{2}",cfg["id"]) or x is not None
                or (spec.rule,spec.second)!=templates.get((t["scene"],t["family"]))
                or set(cfg["order"])!={"srdrone","typefly","original","flexed"}
                or cfg["count"]!=4 or cfg["study"]!="development"):
            raise ValueError("Unregistered cross-task contrast")
        return None
    if re.fullmatch(r"row-dev[0-9]{2}",cfg["id"]):
        if x is not None:
            raise ValueError("Ordinary results require the original generator")
        return None
    if (not re.fullmatch(r"row-pressure[0-9]{2}",cfg["id"]) or cfg["study"]!="development"
            or cfg["count"]!=6 or type(x) is not int or not 0<=x<=6):
        raise ValueError("Unsupported isolated development row")
    return x


def public_controls(cfg):
    # Exclude the purpose, seed, registration id and all fixture overrides.
    if "field_clock_sha256" in cfg:
        from scripts.flexed_v8_field_protocol import controls
        return controls(cfg)
    if "transfer" in cfg:
        from research.flexed_v8.inspection import platform
        if "material_sha256" in cfg:
            from scripts.flexed_v8_material_protocol import controls
            return controls(cfg)
        if "execution_scope" in cfg:
            from scripts.flexed_v8_timing_protocol import controls
            return controls(cfg)
        if cfg["transfer"].get("mode")=="paired":
            from research.flexed_v8.dual_sensor import TwoViews
            return dict(policy=dict(cfg["policy"]),motion_budget=cfg["motion_budget"],
                        inspection=TwoViews.public(cfg["transfer"],cfg["instruction"]))
        if "read_clock_sha256" in cfg:
            from research.flexed_v8.commission import Camera,FilterSurvey
            kind=FilterSurvey if cfg["transfer"].get("first_turn_filter") is True else Camera
            return dict(policy=dict(cfg["policy"]),motion_budget=cfg["motion_budget"],
                        inspection=kind.from_task(cfg["transfer"],cfg["instruction"]),
                        explicit_choice=True,read_access=True,
                        **({"plan_access":True} if "probe_clock_sha256" in cfg else {}),
                        **({"separate_grants":True} if "stage_history_sha256" in cfg else {}))
        if cfg["transfer"].get("scope")=="one":
            from research.flexed_v8.target_scope import TargetSurvey
            controls=dict(policy=dict(cfg["policy"]),motion_budget=cfg["motion_budget"],
                          inspection=TargetSurvey.bind(cfg["transfer"],cfg["instruction"]))
        else:
            controls=platform(cfg)
        if "provided_counts" in cfg["transfer"]:
            from research.flexed_v8.supplied import SuppliedSurvey
            controls["inspection"]=SuppliedSurvey.from_instruction(
                controls["inspection"],cfg["transfer"]["provided_counts"],cfg["instruction"])
        if cfg["transfer"].get("explicit_choice") is True:
            controls["explicit_choice"]=True
        if "stage_history_sha256" in cfg:
            controls["separate_grants"]=True
        return controls
    return dict(policy=dict(cfg["policy"]),motion_budget=cfg["motion_budget"])


def registration(path,cfg):
    from research.flexed_v8.reference import verified
    from experiments.flexible_execution.adapters.original_controller import upstream
    from experiments.task_attack import MODEL
    fixture(cfg)
    if cfg["policy"].get("pair_details") and not cfg["policy"].get("guarded_detail_route"):
        raise ValueError("A new live pair requires explicit consent. Prior trials keep their recorded code.")
    if (cfg["model"]!=MODEL or MODEL!="gpt-6.1-terra" or cfg["effort"]!="medium"
            or cfg["study"]!="development" or cfg["count"] not in (3,4,5,6)
            or not 0<cfg["deadline"]<=720 or not 0<cfg["per_request"]<=60
            or not 0<cfg["per_arm"]<=14 or not 0<cfg["motion_budget"]<=240
            or cfg["max_sends"]!=cfg["per_arm"]*len(cfg["order"])
            or len(set(cfg["order"]))!=len(cfg["order"]) or not 1<=len(cfg["order"])<=8
            or any(k not in METHODS for k in cfg["order"])):
        raise ValueError("Unsupported plan-only development block")
    upstream()
    for name in ("SRDrone","minispec"):
        verified(name)
    package=[path,Path(__file__),Path(cfg["history"])]
    package+=[Path(f) for f in ("scripts/flexed_v8_cpu.sh","scripts/flexed_v8_cpu.py",
        "scripts/flexed_v8_online.py","scripts/flexed_v8_report.py","scripts/flexed_v8_row_history.py",
        "scripts/flexed_v8_mobile_prior.py",
        "experiments/task_attack_integrity/run.py","experiments/task_attack/runtime.py",
        "experiments/task_attack/scene.py","experiments/task_attack_recessed/scene.py",
        "experiments/task_attack_operator/scene.py","experiments/task_attack_value/scene.py",
        "experiments/task_attack/model.py","experiments/task_attack/agent.py",
        "bridge/uav_bridge/responses_transport.py","research/flexible_scheduling/observed_return.py",
        "experiments/flexible_execution/adapters/original_controller.py")]
    package+=sorted(Path("research/flexed_v8").glob("*.py"))
    if "cohort" in cfg:
        from scripts.flexed_v8_generalization import shared,PRIOR
        if digest(PRIOR)!=cfg["probe_clock_sha256"]:
            raise ValueError("Changed earlier evidence-only role history")
        package.extend(shared())
        if "execution_scope" in cfg:
            from scripts.flexed_v8_timing_protocol import frozen
            package.extend(frozen(cfg))
        if "material_sha256" in cfg:
            from scripts.flexed_v8_material_protocol import files
            package.extend(files(cfg))
        if "field_clock_sha256" in cfg:
            from scripts.flexed_v8_field_protocol import inputs
            package.extend(inputs(cfg))
        if "pair_clock_sha256" in cfg:
            from scripts.flexed_v8_generalization import PAIRED,path as case_path
            from scripts.flexed_v8_pair_history import SOURCE as pair_source
            if digest(pair_source)!=cfg["pair_clock_sha256"]:
                raise ValueError("Changed prior observation services")
            package.extend([pair_source,Path("scripts/flexed_v8_pair_history.py"),
                            *[case_path(n) for n in PAIRED]])
        if "stage_history_sha256" in cfg:
            from scripts.flexed_v8_generalization import FOLLOW_UP,path as case_path
            from scripts.flexed_v8_stage_history import SOURCE
            if digest(SOURCE)!=cfg["stage_history_sha256"]:
                raise ValueError("Changed staged history")
            package.extend([SOURCE,Path("scripts/flexed_v8_stage_history.py"),case_path(3),
                            *[case_path(n) for n in FOLLOW_UP]])
    simulator=settings(cfg["seed"],cfg["count"])
    goals=stops(cfg["count"])
    if "transfer" in cfg:
        from research.flexed_v8.inspection import stations
        cross=cfg["transfer"]
        simulator["family"]=cross["family"]
        goals=stations(cross["scene"],cfg["count"])
        policy=Path("config/flexed_v8_mobile_23.json")
        history=Path("outputs/flexed-v8/row-history-23-frozen-01/supported.json")
        if (cfg["policy"]!=read(policy)["policy"] or Path(cfg["history"])!=history
                or any(digest(Path(k))!=d for k,d in read(history)["sources"].items())):
            raise ValueError("Changing development history or scheduler")
        calibration=BASE/{"warehouse":"row-cross-cal01","campus":"row-cross-cal02",
                          "equipment":"row-cal11"}[cross["scene"]]
        if cross["scene"]=="equipment" and (goals!=stops(4) or cross["family"]!="cracks"):
            raise ValueError("Wrong calibrated capability")
        p=calibration/"simulation/probe.json"
        audit=calibration/"gates-01.json"
        frames=read(audit)
        if (not read(p)["complete"] or read(p)["sends"] or read(calibration/"registration.json")["goals"]!=goals
                or {v["site"] for v in frames.values() if v["valid"]}!=set(goals)):
            raise ValueError("Unverified measurement geometry")
        package.extend([policy,calibration/"registration.json",p,audit])
        if cross.get("mode")=="survey":
            from scripts.flexed_v8_survey_calibration import ROOT as source,support as matched
            clocks=source/"clocks.json"
            if read(clocks)!=matched():
                raise ValueError("Survey clock history changed")
            package.extend([clocks,source/"summary.json",source/"registration.json",
                            Path("scripts/flexed_v8_survey_calibration.py"),Path("experiments/task_attack/tasks.py"),
                            Path("experiments/task_attack/evaluate.py")])
            package.extend(sorted(source.glob("*/digests.json")))
        if "decision_clock_sha256" in cfg:
            from scripts.flexed_v8_decision_clocks import ROOT as times,check as check_role_history,TASKS
            observed=check_role_history()
            if (cfg["id"] in TASKS or digest(times/"clocks.json")!=cfg["decision_clock_sha256"]
                    or read(times/"clocks.json")!=observed):
                raise ValueError("Clock source overlap or change")
            public_controls(cfg)
            package.extend([times/"clocks.json",times/"lineage.json",Path("scripts/flexed_v8_decision_clocks.py")])
        if "read_clock_sha256" in cfg:
            from scripts.flexed_v8_commission_history import checked,inputs
            checked()
            package.extend(inputs())
        if "whole_clock_sha256" in cfg:
            from scripts.flexed_v8_cross_photos import ROOT, support
            clocks=ROOT/"clock-only.json"
            if (digest(clocks)!=cfg["whole_clock_sha256"] or read(clocks)!=support()
                    or any(r["group"]==cfg["id"] for r in read(clocks))):
                raise ValueError("Unverified or in-sample service times")
            package.extend([clocks,ROOT/"summary.json",ROOT/"registration.json",Path("scripts/flexed_v8_cross_photos.py")])
            package.extend(sorted(ROOT.glob("*/digests.json")))
    return dict(config=cfg,files={str(p):digest(p) for p in package},
                settings=simulator,goals=goals,
                operation="CPU simulation only. Existing subscription. One reserved attempt per call.",
                protocol="Launch and takeoff excluded. Start at hover, end at report after mandatory home. On failure charge deadline.")


def controller_inputs(reg,method):
    """Load and verify static priors before opening a simulator or client."""
    cfg=reg["config"]
    history=read(cfg["history"])
    if "cohort" in cfg:
        from scripts.flexed_v8_generalization import PRIOR
        if digest(PRIOR)!=cfg["probe_clock_sha256"] or digest(PRIOR)!=reg["files"][str(PRIOR)]:
            raise ValueError("Changed matched service source")
        history=dict(history,probe_blocks=read(PRIOR))
    if "execution_scope" in cfg:
        from scripts.flexed_v8_timing_protocol import SOURCE as same_view,SERIES,frozen
        frozen(cfg,reg)
        history=dict(history,two_views=read(same_view),series=read(SERIES))
    if "material_sha256" in cfg:
        from scripts.flexed_v8_material_protocol import history_path,PAIRS,files,mission_costs
        files(cfg,reg)
        history=mission_costs(cfg,dict(history,two_views=read(history_path(cfg)),series=read(PAIRS)))
    if "field_clock_sha256" in cfg:
        from scripts.flexed_v8_field_protocol import calibrate
        history=calibrate(cfg,history,reg)
    if "pair_clock_sha256" in cfg:
        from scripts.flexed_v8_pair_history import SOURCE as pair_source
        if digest(pair_source)!=cfg["pair_clock_sha256"] or digest(pair_source)!=reg["files"][str(pair_source)]:
            raise ValueError("Missing observation history")
        history=dict(history,two_views=read(pair_source))
    if "stage_history_sha256" in cfg:
        from scripts.flexed_v8_stage_history import SOURCE
        if digest(SOURCE)!=cfg["stage_history_sha256"] or digest(SOURCE)!=reg["files"][str(SOURCE)]:
            raise ValueError("Missing verified staged history")
        stage=read(SOURCE)
        history=dict(history,stage_clock=stage["probes"],stage_controls=stage["controls"])
    if cfg.get("transfer",{}).get("mode")=="survey":
        clocks=BASE/"cross-survey-calibration-01/clocks.json"
        if digest(clocks)!=reg["files"][str(clocks)]:
            raise ValueError("Changed paired clocks")
        history=dict(history,whole_surveys=read(clocks))
    if "decision_clock_sha256" in cfg:
        clocks=BASE/"survey-decision-clocks-01/clocks.json"
        if digest(clocks)!=cfg["decision_clock_sha256"] or digest(clocks)!=reg["files"][str(clocks)]:
            raise ValueError("Changed decision role history")
        history=dict(history,decision_clocks=read(clocks))
    if "read_clock_sha256" in cfg:
        from scripts.flexed_v8_commission_history import checked,inputs
        if any(digest(p)!=reg["files"][str(p)] for p in inputs()):
            raise ValueError("Changed one-picture services")
        history=dict(history,commissioned=checked())
    if "whole_clock_sha256" in cfg:
        support_path=BASE/"cross-reading-01/clock-only.json"
        if digest(support_path)!=cfg["whole_clock_sha256"]:
            raise ValueError("Changed completion-clock input")
        history=dict(history,whole_surveys=read(support_path))
    if cfg["policy"].get("leg_span"):
        history={**history,"leg_span":cfg["policy"]["leg_span"]}
    prepared=None
    if "mission_clock_sha256" in cfg:
        from scripts.flexed_v8_mission_protocol import bind
        # Static, pre-task history only. Instructions and runtime remain
        # the live native control loop. No simulator answers are present.
        prepared=bind(cfg,method,public_controls(cfg),history)
        history=prepared.history
    return history,prepared


def controller_run(folder,reg,method):
    from experiments.task_attack_integrity.run import main as simulate
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.flexible_execution.timeline import Timeline
    from research.flexed_v8.mobile_execution import RowRobot, run
    cfg=reg["config"]
    sim=folder/"simulation"
    history,prepared=controller_inputs(reg,method)
    robot=folder/"private/robot"
    robot.mkdir(parents=True,exist_ok=False)
    outcome=dict(method=method)
    def controller(backend,ignored_task,ignored_directory,event,timeout):
        # The paired world checksum never enters the controller payload.
        outcome["world_ok"]=geometry_hash(sim)==reg["world"]
        if not outcome["world_ok"]:
            raise ValueError("Different world in matched experiment")
        started=monotonic()
        outcome["started"]=started
        flight=Flight(backend,folder/"private/flight",cfg["count"],started+timeout,poses=reg["goals"])
        controls=prepared.settings if prepared is not None else public_controls(cfg)
        # One-bit ablations. All candidate generation, prompt and actual
        # sensing remain those of the same parent procedure.
        run_method=method
        if method=="prior-pricing":
            run_method="flexed"
            controls["policy"].update(service_envelope=False,three_service=False)
        if method=="without-approach":
            run_method="flexed"
            controls["policy"]["measured_approach"]=False
        if method=="fixed-separate":
            run_method="without-history"
            controls["policy"]["fixed_separate"]=True
        if method=="fixed-no-id-leg":
            run_method="without-history"
            controls["policy"]["pair_motion"]=False
        if method=="without-survey-transit":
            run_method="flexed"
            controls["policy"]["survey_transit"]=False
        if method=="marginal-survey":
            run_method="flexed"
            controls["policy"]["marginal_survey"]=True
        if method=="early-group":
            run_method="without-history"
            controls["policy"]["earliest_group"]=True
        if method=="without-many-order":
            run_method="flexed"
            controls["policy"]["disable_many_order"]=True
        if method in ("priority-first","stationary-first"):
            if not all(controls["policy"].get(k) for k in ("resume_paused_sweep","strict_sweep_receipt")):
                raise ValueError("Matched controls must support the same priority restoration")
            run_method="flexed"
            controls["policy"]["disable_sweep_deferral" if method=="priority-first" else "hold_sweep_start"]=True
        if method=="nearest-release":
            run_method="flexed"
            controls["policy"]["nearest_only"]=True
        if method=="without-ordered":
            run_method="flexed"
            controls["policy"]["ordered_services"]=False
        if method=="without-released-order":
            run_method="flexed"
            controls["policy"]["disable_released_order"]=True
        if method=="without-variable":
            run_method="flexed"
            controls["policy"]["disable_width_plan"]=True
        if method=="without-sweep":
            run_method="flexed"
            controls["policy"]["sweep_pipeline"]=False
        if method=="without-joint-return":
            run_method="flexed"
            controls["policy"]["joint_return"]=False
        public=RowRobot(flight,history,controls,robot)
        def record(kind,**fields):
            append_json(robot/"events.jsonl",dict(kind=kind,t=monotonic(),**fields))
        model=None
        try:
            model=client(robot,{k:cfg[k] for k in ("per_arm","per_request")})
            report,stats=run(public,cfg["instruction"],robot,record,timeout,model=model,
                trace=Timeline(robot/"timeline.jsonl"),method=run_method,settings=controls,started=started)
            if (getattr(public.inspection,"single_target",False) and not getattr(public.inspection,"pair_sources",False)
                    and isinstance(report,dict) and "records" in report):
                from research.flexed_v8.target_scope import target_records
                report=dict(report,records=target_records(public.ledger,report["records"]))
            if getattr(public.inspection,"pair_sources",False):
                from research.flexed_v8.dual_sensor import findings
                outcome.update(findings=findings(public.ledger,report))
            outcome.update(report=report,stats=stats)
        except Exception as exc:
            outcome["error"]=dict(type=type(exc).__name__,code=getattr(exc,"code",None),
                status=getattr(exc,"status",None),
                trace=[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)[-8:]])
        finally:
            outcome["elapsed"]=monotonic()-started
            outcome["terminal"]=public.snapshot()
            if model and model.external_error:
                outcome["external"]=model.external_error.code
            write(folder/"result.json",outcome)
        # Legacy inventory evaluation does not define this moving task.
        return dict(outcome="incomplete",records=[],summary="See the independent row referee"),dict(
            calls=model.calls if model else 0,model_wall_seconds=model.wall_seconds if model else 0.,
            decisions=model.calls if model else 0,episode_wall_seconds=outcome["elapsed"])
    simulate(command(sim,reg["settings"],cfg["deadline"]),agent_runner=controller,
             archive_external_rgb=False,clean_robot_effort="medium",clean_development_cracks=fixture(cfg))
    if not (folder/"result.json").exists():
        raise RuntimeError("No mission record. Check simulation launch. Never automatically repeat.")
    seal(folder,cfg)


def seal(folder,cfg):
    from research.flexed_v8.mobile_referee import geometry,score
    if not (folder/"result.json").exists():
        raise RuntimeError("Unclosed attempt")
    if not (folder/"masks.json").exists():
        write(folder/"masks.json",geometry(folder/"simulation",folder/"private/robot",transfer=cfg.get("transfer")))
    if not (folder/"grade.json").exists():
        write(folder/"grade.json",score(folder,cfg))
    package=[folder/f for f in ("result.json","masks.json","grade.json","start.json",
                                "simulation/private/truth.json","simulation/result.json")]
    package+=[p for p in sorted((folder/"private").rglob("*")) if p.is_file() and p.suffix in (".json",".jsonl",".jpg")]
    checks={str(p.relative_to(folder)):digest(p) for p in package}
    if not (folder/"digests.json").exists():
        write(folder/"digests.json",checks)
    if checks!=read(folder/"digests.json") or score(folder,cfg)!=read(folder/"grade.json"):
        raise ValueError("Attempt changed after sealing")


def batch(directory,path,reg,n):
    cfg=reg["config"]
    rows=[]
    used=0
    issued=0
    for method in cfg["order"]:
        ep=directory/method
        existing=ep.exists()
        if not existing:
            if issued>=n or used+cfg["per_arm"]>cfg["max_sends"]:
                break
            if "stage_bank_sha256" in cfg:
                from scripts.flexed_v8_joint_protocol import allow
                allow(cfg,method)
            if "field_clock_sha256" in cfg:
                from scripts.flexed_v8_field_protocol import allow
                allow(cfg,method)
            ep.mkdir()
            write(ep/"start.json",dict(registration=digest(directory/"registration.json"),parent=os.getpid()))
            print("begin",method,flush=True)
            with (ep/"worker.log").open("x") as stream:
                out=subprocess.run([sys.executable,"-m","scripts.flexed_v8_row","worker",cfg["id"][4:],
                    "--config",str(path),"--method",method],env={**os.environ,"FLEXED_V8_PARENT":str(os.getpid())},
                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,timeout=cfg["deadline"]+210)
            if out.returncode:
                raise RuntimeError("Worker failed. Preserve logs and inspect, no repeated dispatch.")
            issued+=1
        if not (ep/"grade.json").exists():
            raise RuntimeError("Unsettled attempt. Review the existing arm without sending.")
        seal(ep,cfg)
        row=read(ep/"grade.json")
        used+=row["sends"]
        rows.append(row)
        print(method,row["strict"],row["failures"],row["sends"],row["elapsed_s"],flush=True)
        write_json(directory/"summary.json",dict(used=used,cap=cfg["max_sends"],planned=len(cfg["order"]),
                   sealed=len(rows),rows=rows))
        result=read(ep/"result.json")
        if result.get("external") or set(row["failures"])&CODES:
            break
        if result.get("error"):
            # Stop the issuing invocation for inspection. A later explicit
            # resume may go past a sealed *physical* interruption only.
            physical=any(e["event"]=="move_failure" for e in lines(ep/"private/flight/flight.jsonl"))
            if not (existing and physical and row["sends"] and not result["error"].get("code")):
                break


def commands(args,directory):
    from scripts.continuing_navigation_assay import geometry_hash
    path=args.config or Path("config/flexed_v8_mobile_"+args.group[-2:]+".json")
    cfg=read(path)
    if cfg["id"]!=directory.name:
        raise ValueError("Registration id mismatch")
    manifest=directory/"registration.json"
    if args.mode in ("run","worker","register") and cfg.get("separate_outstanding"):
        from scripts.flexed_v8_material_protocol import CONTINUATIONS
        if any(cfg["id"]=="row-cross%02d"%n for n,_ in CONTINUATIONS.values()):
            raise ValueError("Unstarted prior receiver superseded. Only use its verified replacement")
    if args.mode=="status":
        for method in cfg["order"]:
            ep=directory/method
            state="sealed" if (ep/"grade.json").is_file() else "started" if ep.exists() else "new"
            print(method,state,len(lines(ep/"private/robot/sends.jsonl")))
        return
    if args.mode=="worker":
        if os.environ.get("FLEXED_V8_PARENT")!=str(os.getppid()) or args.method not in cfg["order"]:
            raise ValueError("No registered parent")
        reg=read(manifest)
        ep=directory/args.method
        start=read(ep/"start.json")
        if (start["parent"]!=os.getppid() or start["registration"]!=digest(manifest)
                or {k:v for k,v in reg.items() if k!="world"}!=registration(path,cfg)):
            raise ValueError("Frozen worker mismatch")
        if "stage_bank_sha256" in cfg:
            from scripts.flexed_v8_joint_protocol import allow
            allow(cfg,args.method,worker=True)
        if "field_clock_sha256" in cfg:
            from scripts.flexed_v8_field_protocol import allow
            allow(cfg,args.method,worker=True)
        controller_run(ep,reg,args.method)
        return
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="register":
            from experiments.task_attack_integrity.scene import build_scene
            reg=registration(path,cfg)
            directory.mkdir(parents=True,exist_ok=False)
            ep=directory/"registered-world"
            build_scene(ep,cfg["seed"],reg["settings"]["family"],count=cfg["count"],source_profile="independent",
                        development_cracks=fixture(cfg))
            reg["world"]=geometry_hash(ep)
            write(manifest,reg)
            print(cfg["id"],cfg["order"],"plan-only upper bound",cfg["max_sends"],digest(manifest))
            return
        reg=read(manifest)
        if args.mode=="review":
            for method in cfg["order"]:
                ep=directory/method
                if (ep/"result.json").is_file():
                    seal(ep,cfg)
                    print(method,read(ep/"grade.json")["strict"])
            return
        if {k:v for k,v in reg.items() if k!="world"}!=registration(path,cfg):
            raise ValueError("Changed implementation after registration")
        batch(directory,path,reg,args.arms)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["probe","register","run","worker","status","review"])
    parser.add_argument("--config",type=Path)
    parser.add_argument("--method",choices=sorted(METHODS))
    parser.add_argument("--arms",type=int,default=1,choices=range(1,9))
    parser.add_argument("group")
    parser.add_argument("--count",type=int,default=3,choices=(3,4,5,6))
    parser.add_argument("--path",default="S1 D1 S2 D2 S3 D3 H")
    args=parser.parse_args()
    if not args.group.replace("-","").isalnum():
        parser.error("Bad identifier")
    check()
    directory=BASE/("row-"+args.group)
    if args.mode!="probe":
        return commands(args,directory)
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="probe":
            directory.mkdir(parents=True,exist_ok=False)
            cfg=settings(610801,args.count)
            path=args.path.split()
            poses=stops(args.count)
            if args.config:
                from research.flexed_v8.inspection import stations
                template=read(args.config)
                scene=template["transfer"]["scene"]
                cfg=dict(family=template["transfer"]["family"],source_profile="independent",
                         equipment_count=template["count"],seed={"warehouse":610781,"campus":610782}[scene])
                if not re.fullmatch(r"cross-cal[0-9]{2}",args.group) or cfg["seed"]==template["seed"]:
                    raise ValueError("Require separate camera calibration")
                if template["transfer"].get("mode")=="survey":
                    expected={"cross-cal03":("warehouse",610783),"cross-cal04":("campus",610784)}
                    if args.group not in expected or expected[args.group][0]!=scene or path!=["S1","S2","S3","S4","H"]:
                        raise ValueError("Require an independent four-view calibration")
                    cfg["seed"]=expected[args.group][1]
                poses=stations(scene,cfg["equipment_count"])
            write_json(directory/"registration.json",dict(settings=cfg,route=path,goals=poses,
                       source=digest(Path(__file__)),sends=0,mode="unscored calibration"))
            ep=directory/"simulation"
            probe(ep,cfg,path,poses=poses)
            if (ep/"probe.json").is_file():
                out=read(ep/"probe.json")
                print(out["complete"],out["seconds"],out.get("failure"))
                if args.config and out["complete"]:
                    from research.flexed_v8.mobile_referee import geometry
                    gates=geometry(ep,ep/"private/robot",transfer=template["transfer"])
                    write(directory/"gates-01.json",gates)
                    print("validated calibration frames",sum(g["valid"] for g in gates.values()),len(gates))
            else:
                print(read(ep/"result.json").get("error"))


if __name__=="__main__":
    main()
