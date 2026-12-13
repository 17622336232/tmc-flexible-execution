"""Preregistered, plan-only V8 development. No hardware, payment or queued retry path."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic,time

from experiments.flexible_execution.timeline import Timeline
from experiments.flexible_execution.request_budget import RequestBudget
from experiments.task_attack import MODEL
from experiments.task_attack.model import ModelClient
from experiments.task_attack.runtime import append_json, write_json
from research.flexed_v8.referee import read, lines, score
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write

BASE=Path("outputs/flexed-v8")
RUNTIME=Path("outputs/public-visual/validation-pilot-v1/pilot_manifest.json")
AVAILABLE=("original","common","flexed","typefly","srdrone","without-early","without-defer","without-history")
CODES={"timeout","network_error","server_is_overloaded","subscription_sharing_usage_limit_exceeded",
       "subscription_sharing_usage_unavailable","subscription_sharing_user_unavailable",
       "rate_limit_exceeded","insufficient_quota","authentication_error","invalid_token","invalid_grant",
       "not_signed_in","refresh_interrupted","refresh_expired","plan_usage_disabled"}


def registration(path,cfg):
    from experiments.flexible_execution.public_visual import _house
    runtime=read(RUNTIME)["runtime"]
    for key in ("archive","build_dir","unity_executable","packages","xvfb_run"):
        if not Path(runtime[key]).exists():
            raise ValueError("Missing native simulator "+key)
    if (cfg["model"]!=MODEL or MODEL!="gpt-6.1-terra" or cfg["effort"]!="medium" or cfg["study"]!="development"
            or not 0<cfg["per_request"]<=120 or not 1<=cfg["per_arm"]<=10 or not 0<cfg["deadline"]<=360):
        raise ValueError("Only registered small plan-only Terra medium simulations")
    arms=[(row["id"],k) for row in cfg["cases"] for k in row["order"]]
    if (len(set(arms))!=len(arms) or len(set(r["id"] for r in cfg["cases"]))!=len(cfg["cases"])
        or not 1<=len(arms)<=20 or not 0<cfg["max_sends"]<=len(arms)*cfg["per_arm"]
        or any(k not in AVAILABLE or not re.fullmatch("[a-z0-9-]+",name) for name,k in arms)):
        raise ValueError("Inconsistent arm registration")
    if not re.fullmatch("[a-z0-9-]+",cfg["id"]):
        raise ValueError("Invalid block")
    for case in cfg["cases"]:
        if case["house"] not in (29,56):
            raise ValueError("Only previously exposed development houses")
    sources=[Path(__file__),Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py"),
             Path("experiments/task_attack/agent.py"),Path("research/flexible_scheduling/natural_frontier.py"),
             Path("experiments/flexible_execution/adapters/native_room.py"),Path("experiments/flexible_execution/adapters/original_controller.py"),
             Path("research/flexed_v8/referee.py"),Path("research/flexed_v8/history.py"),
             Path("research/flexed_v8/schedule.py")]
    if any(m!="original" for _,m in arms):
        sources.extend(sorted(Path("research/flexed_v8").glob("*.py")))
    if cfg.get("history"):
        sources.append(Path(cfg["history"]))
    return {"config_hash":digest(path),"config":cfg,
            "files":{str(p):digest(p) for p in sources},
            "worlds":{str(n):_house(Path(runtime["archive"]),n)[1] for n in set(x["house"] for x in cfg["cases"])},
            "runtime_hash":digest(RUNTIME),"arm_order":[list(v) for v in arms],
            "route":"existing ChatGPT plan only, no paid API, one send per request",
            "previous_batches":"immutable; prior formal, V6, development and V8 ledgers separate"}


class RobotModel(ModelClient):
    def request(self,instructions,data,images=(),attempt_limit=1):
        return super().request(instructions,data,images,attempt_limit=1)


def client(robot, cfg):
    from uav_bridge.chatgpt_auth import CredentialStore
    store=CredentialStore(directory=Path.home()/"uav/Diff-VLA/.runtime/chatgpt")
    status=store.status()
    if not (status["signed_in"] and status["plan_usage_enabled"] and store.is_model_available(MODEL)):
        raise RuntimeError("Existing project plan or exact model unavailable")
    return RobotModel(robot/"model_calls.jsonl",timeout=cfg["per_request"],effort="medium",
                      credential_store=store,request_budget=RequestBudget(robot/"sends.jsonl",cfg["per_arm"]),
                      experiment="flexed-v8-simulation")


def instrument(backend,robot):
    def wrap(kind,fn):
        busy=False
        def call(*args,**kw):
            nonlocal busy
            if busy:
                return fn(*args,**kw)
            busy=True
            row=dict(kind=kind,start=monotonic(),ok=False,before=backend.snapshot())
            try:
                answer=fn(*args,**kw)
                row["ok"]=True
                return answer
            finally:
                busy=False
                row.update(end=monotonic(),after=backend.snapshot())
                append_json(robot/"physical.jsonl",row)
        return call
    backend.observe=wrap("photo",backend.observe)
    backend.move=wrap("move",backend.move)


def run_policy(backend,task,robot,method,cfg,model):
    def event(kind,**fields):
        append_json(robot/"events.jsonl",dict(kind=kind,t=monotonic(),**fields))
    trace=Timeline(robot/"timeline.jsonl")
    if method=="original":
        from experiments.flexible_execution.adapters.original_controller import run
        return run(backend,task,robot,event,cfg["deadline"],model=model,trace=trace)
    if method in ("typefly","srdrone"):
        from research.flexed_v8.baselines import run
        return run(backend,task,robot,event,cfg["deadline"],model=model,trace=trace,method=method)
    from research.flexed_v8.native import run
    return run(backend,task,robot,event,cfg["deadline"],model=model,trace=trace,method=method,
               history=read(cfg["history"]),settings=cfg["policy"])


def worker(folder,cfg,case,method,reg,smoke):
    from experiments.flexible_execution.public_visual import open_controller,_house
    from experiments.flexible_execution.adapters.native_room import NativeRoomBackend
    runtime=read(RUNTIME)["runtime"]
    world,world_hash=_house(Path(runtime["archive"]),case["house"])
    if reg["worlds"][str(case["house"])]!=world_hash:
        raise RuntimeError("World mismatch")
    episode=folder/case["id"]/method
    robot=episode/"private/robot"
    robot.mkdir(parents=True,exist_ok=False)
    instance=backend=model=None
    run={"method":method,"live":not smoke,"world":world_hash}
    try:
        instance=open_controller(world,Path(runtime["build_dir"]),"opengl",os.environ["DISPLAY"],segmentation=True)
        backend=NativeRoomBackend(instance)
        # All controllers receive the same actual capability, measured origin and units.
        p=backend.anchor
        backend.scene["catalog"]["scene_conditions"].update(
            capability="Stationary RGB camera only. No translation, approach or drone flight. Use move with unchanged x,y,z and absolute yaw in radians. From origin left=+pi/2, right=-pi/2. A turn between sides passes through front. All turns are measured. Static during this run.",
            origin=p, permission="For conditional checks require the triggering fact returned in an earlier response before reading. Actual images required for positive and negative fields. A true visible field means a visible instance of the named class in its specified view.")
        instrument(backend,robot)
        run["anchor"]=p
        if smoke:
            run["started"]=monotonic()
            for i,n in enumerate((0,1,-1,0),1):
                if i>1:
                    backend.move({**p["position"],"yaw":p["yaw"]+n*1.5707963267948966})
                obs,_=backend.observe()
                image=robot/("onboard_%04d.jpg"%i)
                image.write_bytes(obs.pop("data"))
                write_json(image.with_suffix(".json"),{**obs,"image_id":image.stem,"sha256":digest(image)})
        else:
            model=client(robot,cfg)
            run["started"]=monotonic()
            report,stats=run_policy(backend,case["instruction"],robot,method,cfg,model)
            run.update(report=report,stats=stats)
    except Exception as exc:
        import traceback
        run["error"]=dict(type=type(exc).__name__,code=getattr(exc,"code",None),status=getattr(exc,"status",None),
                          trace=[(Path(t.filename).name,t.lineno,t.name) for t in traceback.extract_tb(exc.__traceback__)][-10:])
    finally:
        now=monotonic()
        if "started" in run:
            run["elapsed"]=now-run["started"]
        if model and model.external_error:
            run["external"]=model.external_error.code
        try:
            if backend is not None:
                run["terminal"]=backend.snapshot()
                backend.archive_scoring(episode,{f[0]:f[1] for f in case["referee"]["fields"]})
        except Exception as exc:
            run["referee_error"]=type(exc).__name__
        finally:
            write(episode/"result.json",run)
            if instance is not None:
                instance.stop()


def summarize(folder,reg,smoke=False):
    cfg=reg["config"]
    rows=[]
    for case in cfg["cases"]:
        for m in case["order"]:
            ep=folder/case["id"]/m
            if not (ep/"result.json").exists():
                continue
            if smoke:
                rows.append(read(ep/"result.json"))
            else:
                detail=score(ep,case,cfg)
                rows.append(detail)
                if not (ep/"grade.json").exists():
                    write(ep/"grade.json",detail)
                if detail!=read(ep/"grade.json"):
                    raise ValueError("Score changed since sealing")
    sent=sum(len(lines(p)) for p in folder.glob("*/*/private/robot/sends.jsonl"))
    report={"used":sent,"block_cap":cfg["max_sends"],"sealed":len(rows),
            "planned":len(reg["arm_order"]),"smoke":smoke,"rows":rows}
    write_json(folder/"summary.json",report)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("command",choices=("lock","smoke","run","status","worker"))
    parser.add_argument("--slot",type=int)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--arms",type=int,default=1)
    parser.add_argument("--smoke-attempt",type=int,default=1)
    args=parser.parse_args()
    cfg=read(args.config)
    reg=registration(args.config,cfg)
    folder=BASE/cfg["id"]
    smoke=args.command=="smoke" or args.smoke
    if smoke:
        folder=folder/("smoke" if args.smoke_attempt==1 else "smoke-%d"%args.smoke_attempt)
    lock=folder/"registration.json"
    if args.command=="status":
        print((folder/"summary.json").read_text())
        return
    if args.command=="lock" or (smoke and args.command=="smoke" and not lock.exists()):
        folder.mkdir(exist_ok=True,parents=True)
        write(lock,reg)
        if not smoke:
            print(folder,digest(lock))
            return
    if read(lock)!=reg:
        raise RuntimeError("Registered study has changed. Preserve records and create a separate revision.")
    if args.command=="worker":
        name,method=reg["arm_order"][args.slot]
        case=next(r for r in cfg["cases"] if r["id"]==name)
        begin=folder/name/method/"start.json"
        if read(begin)["parent"]!=os.environ.get("FLEXED_V8_PARENT") or (begin.parent/"result.json").exists():
            raise RuntimeError("No active registered reservation")
        worker(folder,cfg,case,method,reg,smoke)
        return
    from scripts.continuing_room_study import worker_command
    with (BASE/"service.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done=0
        for ix,(name,method) in enumerate(reg["arm_order"]):
            if done>=args.arms:
                break
            ep=folder/name/method
            if (ep/"result.json").exists():
                outcome=read(ep/"result.json")
                err=outcome.get("error",{})
                if (outcome.get("external") or err.get("code") in CODES
                    or err.get("status") in (401,403,429) or outcome.get("referee_error")
                    or "started" not in outcome):
                    print("Sealed external or setup failure. Stopped before next reservation.",flush=True)
                    break
                continue
            if ep.exists():
                raise RuntimeError("Unsettled slot exists. No automatic resends.")
            if not smoke and summarize(folder,reg)["used"]+cfg["per_arm"]>cfg["max_sends"]:
                print("Registered block budget insufficient for a full arm")
                break
            ep.mkdir(parents=True,exist_ok=False)
            parent=str(os.getpid())
            write(ep/"start.json",dict(parent=parent,lock=digest(lock),at=time()))
            cmd,env=worker_command(read(RUNTIME)["runtime"],{"id":name},method,False,folder)
            env["FLEXED_V8_PARENT"]=parent
            cmd=cmd[:cmd.index(sys.executable)+1]+["-m","scripts.flexed_v8_online",str(args.config),
                                                   "worker","--slot",str(ix)]
            if smoke:
                cmd.extend(["--smoke","--smoke-attempt",str(args.smoke_attempt)])
            print("begin",name,method,"smoke" if smoke else "live",flush=True)
            with (ep/"worker.log").open("x") as f:
                res=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=cfg["deadline"]+210)
            if res.returncode!=0 or not (ep/"result.json").exists():
                raise RuntimeError("Check isolated simulator worker log before resuming.")
            report=summarize(folder,reg,smoke)
            print(json.dumps(report["rows"][-1],ensure_ascii=False),flush=True)
            done+=1
            if read(ep/"result.json").get("error"):
                break


if __name__=="__main__":
    main()
