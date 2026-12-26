"""One new arm after a settled overload. Never reissue the failed attempt.

Unlike a 503 before generation this incident has a 200 transport and a
terminal service event before any text. No account, permission, rate or
quota errors qualify. Keep the immutable registered worker and adjudicator.
"""
from argparse import ArgumentParser
from pathlib import Path
import fcntl
import os
import subprocess
import sys
from math import isfinite
from experiments.task_attack.runtime import write_json
from scripts import flexed_v8_joint_protocol as joint, flexed_v8_field_protocol as field
from scripts.flexed_v8_joint_protocol import BASE,path,digest,lines,read,write
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_mobile_resume import review_key,check_before_start
from scripts.flexed_v8_plan_ready import check as session_ready


def protocol(n):
    """Choose the one registered source of both configuration and admission."""
    if type(n) is int:
        if n in joint.GROUPS:
            return joint
        if n in field.GROUPS:
            return field
        if n in range(88,92):
            from scripts import flexed_v8_choice_protocol as extension
            if extension.authorized():
                return extension
    raise ValueError("No registered overload protocol")


def settled(result,calls,grade,cfg):
    code="server_is_overloaded"
    target=dict(type="TransportError",code=code,status=200)
    last=calls[-1] if calls else {}
    described=result.get("error") or {}
    if (result.get("external") or len(calls)<2 or not grade.get("strict") is False
            or grade["restricted_s"]!=cfg["deadline"] or grade["sends"]!=len(calls)
            or not {code,"failed-request"}<=set(grade["failures"])
            or any(row.get("error") or not row.get("output") for row in calls[:-1])
            or last.get("output") is not None or last.get("error")!=target
            or {k:v for k,v in described.items() if k!="trace"}!=target):
        return False
    trace=last.get("service_phase_seconds",{})
    connection=last.get("connection_phase_seconds",{})
    if not ({"open","headers","event"}==set(trace) and "submitted" in connection):
        return False
    previous=0.
    for j in calls:
        t,b,limit=(j.get(k) for k in ("dispatched_monotonic_seconds","return_monotonic_seconds",
                                        "effective_timeout_seconds"))
        if (any(type(v) not in (int,float) or not isfinite(v) for v in (t,b,limit))
                or not previous<=t<b or not 0<b-t<=limit<=cfg["per_request"]):
            return False
        previous=b
    return 0<=trace["open"]<=connection["submitted"]<=trace["headers"]<=trace["event"]<=b-t


def walk(n,cfg):
    from scripts.flexed_v8_row import registration,seal
    home=BASE/cfg["id"]
    reg=home/"registration.json"
    if (cfg!=protocol(n).study(n) or read(path(n))!=cfg or
            registration(path(n),cfg)!={k:v for k,v in read(reg).items() if k!="world"}):
        raise ValueError("Unregistered worker or input drift")
    rows=[]
    identities=[]
    failures=[]
    target=None
    used=0
    for method in cfg["order"]:
        ep=home/method
        if not ep.exists():
            target=target or method
            continue
        if target or not (ep/"digests.json").is_file() or read(ep/"start.json")["registration"]!=digest(reg):
            raise ValueError("Unsettled prefix")
        seal(ep,cfg)
        report=read(ep/"result.json")
        g=read(ep/"grade.json")
        records=lines(ep/"private/robot/model_calls.jsonl")
        sends=lines(ep/"private/robot/sends.jsonl")
        errors=check_attempts(sends,records,cfg["per_arm"])
        if ("attempt-ledger" in g["failures"] or g["sends"]!=len(sends)
                or any(s["limit"]!=cfg["per_arm"] for s in sends)):
            raise ValueError("Attempt mismatch")
        rows.append(g)
        used+=len(sends)
        identities.append((method,digest(ep/"digests.json")))
        if errors or report.get("external") or report.get("error"):
            if failures or errors!=1 or not settled(report,records,g,cfg):
                raise RuntimeError("Account or service status requires separate review")
            failures.append(used)
    if len(failures)!=1:
        raise ValueError("Only for an isolated final overload")
    if target:
        protocol(n).allow(cfg,target)
    key=review_key(digest(reg),identities,target)
    return rows,failures,target,key


def supervise(n,review=None):
    from scripts.flexed_v8_row import check
    check()
    cfg=protocol(n).study(n)
    home=BASE/cfg["id"]
    with (BASE/"service.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,failures,method,key=walk(n,cfg)
        print("settled",failures,"next",method,"prefix",key,flush=True)
        if not review or not method:
            return
        used=sum(r["sends"] for r in rows)
        if key!=review or used+cfg["per_arm"]>cfg["max_sends"]:
            raise ValueError("Review this exact prefix first")
        health=check_before_start(failures,used)
        if session_ready()!="ready":
            raise RuntimeError("Existing subscription unavailable")
        protocol(n).allow(cfg,method)
        ep=home/method
        ep.mkdir()
        write(ep/"start.json",dict(registration=digest(home/"registration.json"),parent=os.getpid(),
              supervisor=digest(Path(__file__)),reviewed_prefix=key,overload_positions=failures,
              link_check=health))
        with (ep/"worker.log").open("x") as log:
            p=subprocess.run([sys.executable,"-m","scripts.flexed_v8_row","worker",cfg["id"][4:],
                 "--config",str(path(n)),"--method",method],env={**os.environ,"FLEXED_V8_PARENT":str(os.getpid())},
                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True,timeout=cfg["deadline"]+210)
        if p.returncode:
            raise RuntimeError("Do not retry. Inspect the existing worker.")
        grade=read(ep/"grade.json")
        rows.append(grade)
        write_json(home/"summary.json",dict(used=sum(r["sends"] for r in rows),cap=cfg["max_sends"],
                   planned=len(cfg["order"]),sealed=len(rows),rows=rows,overload_positions=failures))
        print(method,grade["strict"],grade["sends"],grade["elapsed_s"],grade["failures"],flush=True)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("number",type=int)
    ap.add_argument("--reviewed-prefix")
    args=ap.parse_args()
    supervise(args.number,args.reviewed_prefix)
