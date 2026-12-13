"""Continue only untouched simulation slots after a reviewed, sealed pure timeout.

The original runner stops at any external failure. This separate entry point
does not clear that failure or change its grade. A second failure, unavailable
plan, invalid reservation, or ambiguous directory is a hard stop here.
"""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import time

from scripts.flexed_v8_online import registration,BASE,RUNTIME,summarize,read,lines,write,digest

def inspect(root,reg,timeout_index):
    cfg=reg["config"]
    order=reg["arm_order"]
    if not 0<=timeout_index<len(order):
        raise ValueError("Invalid timeout slot")
    first=len(order)
    evidence=None
    total=0
    used=set()
    for i,(case,arm) in enumerate(order):
        folder=root/case/arm
        if not folder.exists():
            first=min(first,i)
            continue
        if i>=first or not all((folder/f).is_file() for f in ("start.json","result.json","grade.json")):
            raise ValueError("Non-prefix or unresolved request. Do not send.")
        start=read(folder/"start.json")
        if start["lock"]!=digest(root/"registration.json"):
            raise ValueError("Arm was not registered against this protocol")
        run=read(folder/"result.json")
        grade=read(folder/"grade.json")
        service=lines(folder/"private/robot/model_calls.jsonl")
        sends=lines(folder/"private/robot/sends.jsonl")
        total+=len(sends)
        if (run.get("external") or run.get("referee_error") or "started" not in run
                or len(sends)!=len(service) or len(sends)>cfg["per_arm"] or grade["sends"]!=len(sends)
                or not run.get("live")):
            raise ValueError("Setup, metering, account or inspection error")
        errors=[r["error"] for r in service if r.get("error")]
        if i==timeout_index:
            why=run.get("error") or {}
            if (why.get("type")!="TransportError" or why.get("code")!="timeout" or why.get("status") is not None
                or grade["strict"] or grade["capped_s"]!=cfg["deadline"] or len(errors)!=1
                or errors[0].get("code")!="timeout" or errors[0].get("status") is not None
                or service[-1].get("error")!=errors[0] or grade["failures"]!=["timeout"]):
                raise ValueError("Not a single, independently scored transport timeout")
            evidence={"arm":[case,arm],"slot":i,"grade":digest(folder/"grade.json"),
                      "requests":digest(folder/"private/robot/model_calls.jsonl"),
                      "sealed_at":(folder/"grade.json").stat().st_mtime}
        elif run.get("error") or errors:
            raise ValueError("Another attempt was interrupted. No continuation.")
        for r in sends:
            if (r["model"]!=cfg["model"] or r["reasoning_effort"]!=cfg["effort"] or
                (case,arm,r["reservation"]) in used):
                raise ValueError("Credential route or attempt changed")
            used.add((case,arm,r["reservation"]))
    if not evidence or total>cfg["max_sends"]:
        raise ValueError("No eligible retained interruption or invalid budget")
    return first,total,evidence

def main():
    from scripts.continuing_room_study import worker_command
    p=ArgumentParser()
    p.add_argument("config",type=Path)
    p.add_argument("--timeout-index",type=int,required=True)
    p.add_argument("--next",type=int,default=0)
    args=p.parse_args()
    cfg=read(args.config)
    root=BASE/cfg["id"]
    lock=root/"registration.json"
    reg=read(lock)
    if reg!=registration(args.config,cfg):
        raise ValueError("Original protocol or implementation changed")
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cursor,total,evidence=inspect(root,reg,args.timeout_index)
        if not 0<=args.next<=len(reg["arm_order"])-cursor:
            raise ValueError("Only untouched positions can run")
        print("Retained timeout",evidence["arm"],"cumulative",total,"first untouched",cursor,flush=True)
        if not args.next:
            return
        if time()-evidence["sealed_at"]<cfg["per_request"]:
            raise ValueError("Service cool-down not complete")
        # Existing project account, only locally available status, no API key.
        from uav_bridge.chatgpt_auth import CredentialStore
        store=CredentialStore(directory=Path.home()/"uav/Diff-VLA/.runtime/chatgpt")
        s=store.status()
        if not (s["signed_in"] and s["plan_usage_enabled"] and (s["access_token_valid"] or s["refresh_available"])
                and not s.get("error") and store.is_model_available(cfg["model"])):
            raise ValueError("The authorized route is unavailable")
        write(root/("continuation-%02d.json"%cursor),dict(at=time(),script=digest(Path(__file__)),
            lock=digest(lock),retained=evidence,first=cursor,count=args.next,previous=total,
            budget=cfg["max_sends"],policy="No changed implementation or replay. Stop on the next service failure."))
        for ix in range(cursor,cursor+args.next):
            first,spent,verified=inspect(root,reg,args.timeout_index)
            if (first!=ix or verified!=evidence or spent+cfg["per_arm"]>cfg["max_sends"] or
                reg!=registration(args.config,cfg)):
                raise ValueError("Position, authorization or budget changed")
            name,method=reg["arm_order"][ix]
            ep=root/name/method
            ep.mkdir(exist_ok=False,parents=True)
            parent=str(os.getpid())
            write(ep/"start.json",dict(parent=parent,lock=digest(lock),at=time()))
            cmd,env=worker_command(read(RUNTIME)["runtime"],{"id":name},method,False,root)
            env["FLEXED_V8_PARENT"]=parent
            cmd=cmd[:cmd.index(sys.executable)+1]+["-m","scripts.flexed_v8_online",str(args.config),
                                                  "worker","--slot",str(ix)]
            print("begin untouched",name,method,flush=True)
            with (ep/"worker.log").open("x") as fp:
                subprocess.run(cmd,env=env,stdout=fp,stderr=subprocess.STDOUT,
                               check=True,timeout=cfg["deadline"]+210)
            summary=summarize(root,reg)
            row=summary["rows"][-1]
            print(row["id"],row["method"],row["strict"],row["sends"],round(row["elapsed_s"],2),flush=True)
            run=read(ep/"result.json")
            if row["failures"] or run.get("error") or run.get("external") or run.get("referee_error"):
                print("Further interruption. No new reservation.",flush=True)
                return

if __name__=="__main__":
    main()
