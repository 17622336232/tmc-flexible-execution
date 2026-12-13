"""Small cross-platform, fresh-camera experiment in the original isolated CPU simulator."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from math import dist,pi
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep
import traceback

from research.flexed_v8.evidence import heading
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines,score
from scripts.flexed_v8_cpu import check,command,pose,ORIGINAL,ROOT
from scripts.flexed_v8_online import BASE,client,instrument,run_policy,write,write_json,CODES

CFG=Path("config/flexed_v8_warehouse.json")
PREFLIGHT=ROOT/"attempt-03/summary.json"


class WarehouseCamera:
    """Expose only measured camera state. No world identities, object masks or controller truth."""
    def __init__(self,platform):
        self.platform=platform
        self.origin=pose(platform)
        self.view_degrees=40
        self.epoch=platform.evidence_scene_epoch()
        if not self.epoch:
            raise RuntimeError("Missing simulator epoch")
        self.scene={"catalog":{"scene_conditions":dict(dynamic=False,state_version=self.epoch,
            view_degrees=self.view_degrees,origin=self.origin,
            capability="Simulated camera at a fixed position. No translation or approach. Use move with current x,y,z and absolute yaw in radians. Left = origin yaw + 40 degrees (0.698131701 rad). Front = origin. These are the only available views. Observe fresh RGB after arrival.",
            permission="For every IF check, its parent must already be confirmed in a previous returned answer. Do not read a child or request a restricted photo before release. Supply records for each active field only, using the exact requested names.")}}

    @property
    def execution_deadline_monotonic(self):
        return self.platform.execution_deadline_monotonic

    @execution_deadline_monotonic.setter
    def execution_deadline_monotonic(self,value):
        self.platform.execution_deadline_monotonic=value

    def snapshot(self):
        return pose(self.platform)

    def evidence_scene_epoch(self):
        return self.platform.evidence_scene_epoch()

    def observe(self):
        begin=monotonic()
        now=self.platform.ros.Time.now().to_sec()
        expected=heading(self.snapshot()["yaw"],self.origin["yaw"],self.view_degrees)
        while True:
            raw,geo=self.platform.observe()
            stamp=raw["ros_stamp"]
            if (stamp>now and expected and heading(raw["yaw"],self.origin["yaw"],self.view_degrees)==expected
                    and self.platform.evidence_scene_epoch()==self.epoch):
                end=monotonic()
                offset=self.platform.ros.Time.now().to_sec()-now
                t=begin+(stamp-now)
                if (t>end+.005 or abs(offset-(end-begin))>.01):
                    raise RuntimeError("Camera clocks diverged")
                # Preserve original sensor time and use a common monotonic
                # frame for both gate/dispatch and camera chronology.
                return {**raw,"sensor_ros_stamp":stamp,"ros_stamp":min(t,end),
                        "sensor_origin":now,"origin_monotonic":begin},geo
            if monotonic()>min(begin+5,self.execution_deadline_monotonic):
                raise RuntimeError("No measured post-arrival exposure")
            sleep(.025)

    def move(self,goal):
        now=self.snapshot()
        target=heading(goal["yaw"],self.origin["yaw"],self.view_degrees)
        if (target not in ("正面","左侧") or
                dist([goal[k] for k in "xyz"],[self.origin["position"][k] for k in "xyz"])>.02):
            raise ValueError("Only declared in-place front and 40-degree left views")
        if heading(now["yaw"],self.origin["yaw"],self.view_degrees)==target:
            return now
        # Request the nominal view using the measured origin. Do not reset
        # the map, teleport or retry a failed planner operation.
        self.platform.move({**self.origin["position"],"yaw":self.origin["yaw"]+(40*pi/180 if target=="左侧" else 0.)})
        after=self.snapshot()
        if heading(after["yaw"],self.origin["yaw"],self.view_degrees)!=target:
            raise RuntimeError("Unexpected measured view")
        return after

    def approach(self,*args):
        raise ValueError("Use the fixed inspection point")


def calibration():
    record=read(PREFLIGHT)
    if not record["complete"] or record["new_sends"]:
        raise ValueError("Camera preflight unavailable")
    profile=read(BASE/"profile-02.json")
    raw=read(BASE/"release-audit-01/summary.json")
    moves=[row["arrival"]-row["at"] for row in record["rows"] if row["requested"]]
    old=read(Path("outputs/continuing/native-acquisition-clocks-dev01/summary.json"))["cases"][0]
    moves.extend(r["motion_s"] for r in old["phases"] if r["view"]=="side")
    profile.update(motions={"正面左侧":moves},captures=[r["capture_s"] for r in record["rows"]],
                   release=raw["training"],latest_events=[],pair=[],
                   archival_motion={"successes":{"median":sum(moves)/len(moves)},"fail":1,"count":len(moves)+1},
                   scope="Measured warehouse motion, no early transfer of room evidence or paired answers. Only conditional approval of a prior check. Medium idle-turn time sensitivity from exposed rooms.")
    profile["artifacts"].update({str(PREFLIGHT):digest(PREFLIGHT),str(BASE/"release-audit-01/summary.json"):digest(BASE/"release-audit-01/summary.json")})
    return profile


def oracle(ep,folder):
    # The only reader of world evaluation files runs after report sealing.
    from scripts.continuing_crossworld_views import copied_renderer
    from scripts.continuing_native_action_binding import visual_instances
    robot=folder/"private/robot"
    masks={}
    truth=read(ep/"private/truth.json")
    with copied_renderer(ep) as (world,renderer):
        for m in sorted(robot.glob("onboard_*.json")):
            row=read(m)
            align,groups=visual_instances(world,renderer,row,m.with_suffix(".jpg"),truth["devices"])
            masks[m.stem]=dict(sha256=row["sha256"],alignment=align,pixels=groups)
    write(folder/"cpu_masks.json",masks)
    write(folder/"scoring_sources.json",{k:r["sha256"] for k,r in masks.items()})
    return masks


def lock(cfg,path):
    from research.flexed_v8.reference import verified
    if (cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium" or cfg["study"]!="development"
           or cfg["per_arm"]>8 or cfg["per_request"]>60 or cfg["deadline"]>300
           or len(cfg["cases"])!=1 or cfg["max_sends"]!=cfg["per_arm"]*len(cfg["cases"][0]["order"])):
        raise ValueError("Unregistered transfer protocol")
    for name in ("SRDrone","minispec"):
        verified(name)
    package=[Path(__file__),Path("scripts/flexed_v8_cpu.py"),Path("scripts/flexed_v8_cpu.sh"),
             Path("scripts/flexed_v8_online.py"),Path("experiments/task_attack_integrity/run.py"),
             Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py"),
             Path("experiments/task_attack/agent.py"),Path(cfg["history"]),path]
    return dict(config=cfg,source=read(ORIGINAL)["cases"][0],preflight=digest(PREFLIGHT),
       files={str(f):digest(f) for f in package+sorted(Path("research/flexed_v8").glob("*.py"))},
       arm_order=[[c["id"],m] for c in cfg["cases"] for m in c["order"]])


def worker(folder,reg,method):
    from experiments.task_attack_integrity.run import main as simulate
    from scripts.continuing_navigation_assay import geometry_hash
    cfg=reg["config"]
    case=cfg["cases"][0]
    ep=folder/"simulation"
    robot=folder/"private/robot"
    robot.mkdir(parents=True,exist_ok=False)
    result={"method":method,"world":reg["source"]["world"]}
    def controller(backend,ignored_task,ignored_directory,event,timeout):
        if geometry_hash(ep)!=reg["source"]["world"]:
            raise ValueError("Paired warehouse geometry mismatch")
        camera=WarehouseCamera(backend)
        instrument(camera,robot)
        model=client(robot,cfg)
        result["anchor"]=camera.origin
        result["started"]=monotonic()
        try:
            report,stats=run_policy(camera,case["instruction"],robot,method,cfg,model)
            result.update(report=report,stats=stats)
        except Exception as exc:
            result["error"]=dict(type=type(exc).__name__,code=getattr(exc,"code",None),
               status=getattr(exc,"status",None),trace=[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)[-6:]])
        finally:
            result["elapsed"]=monotonic()-result["started"]
            result["terminal"]=camera.snapshot()
            if model.external_error:
                result["external"]=model.external_error.code
            write(folder/"result.json",result)
        # The legacy inventory task differs from the registered V8 instruction.
        # Its placeholder teardown score is never a V8 result.
        return dict(outcome="incomplete",records=[],summary="External inspection referee"),dict(
            calls=model.calls,model_wall_seconds=model.wall_seconds,decisions=model.calls,
            episode_wall_seconds=result["elapsed"])
    simulate(command(ep,reg["source"]["settings"],cfg["deadline"]),agent_runner=controller,
             archive_external_rgb=False,clean_robot_effort="medium")
    if not (folder/"result.json").exists():
        raise RuntimeError("Simulation did not reach the registered mission")
    oracle(ep,folder)
    write(folder/"grade.json",score(folder,case,cfg))


def run(folder,reg,count):
    cfg=reg["config"]
    case=cfg["cases"][0]
    issued=0
    grades=[]
    with (BASE/"service.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,method in reg["arm_order"]:
            ep=folder/name/method
            if not ep.exists():
                if issued>=count:
                    break
                ep.mkdir(parents=True)
                write(ep/"start.json",dict(lock=digest(folder/"registration.json"),parent=str(os.getpid())))
                print("begin",name,method,flush=True)
                with (ep/"worker.log").open("x") as log:
                    result=subprocess.run([sys.executable,"-m","scripts.flexed_v8_transfer","worker","--method",method,
                       "--config",str(cfg_path(reg))],env={**os.environ,"FLEXED_V8_PARENT":str(os.getpid())},
                       stdout=log,stderr=subprocess.STDOUT,timeout=cfg["deadline"]+180)
                if result.returncode:
                    raise RuntimeError("Check the sealed worker log, no automatic retry")
                issued+=1
            if not (ep/"grade.json").exists():
                raise RuntimeError("Unsettled slot, no repeated dispatch")
            g=read(ep/"grade.json")
            if g!=score(ep,case,cfg):
                raise ValueError("Grade changed")
            grades.append(g)
            print(method,g["strict"],g["errors"],g["sends"],g["elapsed_s"],flush=True)
            write_json(folder/"summary.json",dict(used=sum(r["sends"] for r in grades),block_cap=cfg["max_sends"],
                         planned=len(reg["arm_order"]),sealed=len(grades),smoke=False,rows=grades))
            outcome=read(ep/"result.json")
            if outcome.get("external") or outcome.get("error") or any(v in CODES for v in g["failures"]):
                break


def cfg_path(reg):
    return next(Path(p) for p in reg["files"] if p.startswith("config/") and p.endswith(".json"))


def main():
    p=ArgumentParser()
    p.add_argument("action",choices=("lock","run","worker","validate"))
    p.add_argument("--config",type=Path,default=CFG)
    p.add_argument("--method")
    p.add_argument("--arms",type=int,default=1)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    check()
    cfg=read(args.config)
    root=BASE/cfg["id"]
    if args.action=="validate":
        from shutil import copytree
        ep=PREFLIGHT.parent/"simulation"
        copytree(ep/"private/robot",args.out/"private/robot")
        results=oracle(ep,args.out)
        print("Independent camera alignment",[(k,v["alignment"]) for k,v in results.items()])
        return
    if args.action=="lock":
        root.mkdir(parents=True,exist_ok=False)
        history=Path(cfg["history"])
        if not history.exists():
            write(history,calibration())
        write(root/"registration.json",lock(cfg,args.config))
        print("registered",digest(root/"registration.json"))
        return
    reg=read(root/"registration.json")
    if reg!=lock(cfg,args.config):
        raise ValueError("Locked implementation changed")
    if args.action=="worker":
        case=cfg["cases"][0]
        method=args.method
        if method not in case["order"]:
            raise ValueError("unknown method")
        folder=root/case["id"]/method
        if read(folder/"start.json")["parent"]!=os.environ.get("FLEXED_V8_PARENT"):
            raise ValueError("No pending reservation")
        worker(folder,reg,method)
        return
    run(root,reg,args.arms)


if __name__=="__main__":
    main()
