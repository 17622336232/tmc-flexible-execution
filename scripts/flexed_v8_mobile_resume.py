"""Reconcile an interrupted group, issuing at most one unstarted arm.

The first moving supervisor stops on any failed transport. Permit a new
position only after independent verification of each finalized single
deadline timeout. Multiple incidents need an explicit digest of all seals,
with successful intervening requests. Never retry a failed or partial arm.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write


def terminal_timeout(outcome,records,send_count,timeout):
    if not records or len(records)!=send_count or outcome.get("external"):
        return False
    failures=[r for r in records if r.get("error")]
    if len(failures)!=1 or failures[0] is not records[-1]:
        return False
    last=records[-1]
    error=last["error"]
    if any(e.get("code")!="timeout" or e.get("type")!="TransportError" or e.get("status") is not None
           for e in (error,outcome.get("error") or {})):
        return False
    dt=last["return_monotonic_seconds"]-last["dispatched_monotonic_seconds"]
    return bool(abs(dt-timeout)<1 and 0<last.get("effective_timeout_seconds",0)<=timeout)


def review_key(reg,seals,new):
    data=json.dumps(dict(registration=reg,contiguous_attempts=seals,next_arm=new),
                    sort_keys=True,separators=(",",":"))
    return sha256(data.encode()).hexdigest()


def admissible(history,review,key):
    """Each later incident must be separated by at least one clean receipt."""
    if not history:
        return False
    if len(history)==1:
        return review in (None,key)
    return (review==key and len(set(history))==len(history)
            and all(a+1<b for a,b in zip(history,history[1:])))


def reconcile(path,issue=False,review=None):
    from experiments.task_attack.runtime import write_json
    from scripts.flexed_v8_row import BASE,registration,seal,check
    check()
    cfg=read(path)
    directory=BASE/cfg["id"]
    manifest=directory/"registration.json"
    reg=read(manifest)
    if {k:v for k,v in reg.items() if k!="world"}!=registration(path,cfg):
        raise ValueError("Runner or data differ from original registration")
    rows=[]
    used=0
    recovered=[]
    positions=[]
    seals=[]
    new=None
    with (BASE/"service.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in cfg["order"]:
            ep=directory/name
            if not ep.exists():
                new=new or name
                continue
            if new or not (ep/"digests.json").is_file():
                raise RuntimeError("Unsettled or noncontiguous attempt")
            seal(ep,cfg)
            if read(ep/"start.json")["registration"]!=digest(manifest):
                raise ValueError("Changed worker registration")
            g=read(ep/"grade.json")
            seals.append((name,digest(ep/"digests.json")))
            rows.append(g)
            used+=g["sends"]
            outcome=read(ep/"result.json")
            calls=lines(ep/"private/robot/model_calls.jsonl")
            if (outcome.get("error") or outcome.get("external") or any(x.get("error") for x in calls)
                    or len(calls)!=g["sends"] or "attempt-ledger" in g["failures"]):
                if (g["strict"] or "timeout" not in g["failures"] or "attempt-ledger" in g["failures"]
                        or not terminal_timeout(outcome,calls,g["sends"],cfg["per_request"])):
                    raise RuntimeError("No continuation after unresolved external or accounting error")
                recovered.append(name)
                positions.append(used)
        def summarize():
            write_json(directory/"summary.json",dict(used=sum(r["sends"] for r in rows),cap=cfg["max_sends"],
                       planned=len(cfg["order"]),sealed=len(rows),rows=rows,
                       prior_timeouts_retained=recovered))
        summarize()
        key=review_key(digest(manifest),seals,new)
        print("sealed",len(rows),"used",used,"timeouts retained",recovered,"next",new,flush=True)
        if new and len(positions)>1:
            print("previous dispatch positions",positions,"review key",key,flush=True)
        if not issue or not new:
            return
        if not admissible(positions,review,key) or used+cfg["per_arm"]>cfg["max_sends"]:
            raise ValueError("Unreviewed seals, adjacent outages or exhausted budget")
        ep=directory/new
        ep.mkdir()
        write(ep/"start.json",dict(registration=digest(manifest),parent=os.getpid(),
              supervisor=digest(Path(__file__)),previous_failed_arms=recovered,reviewed_prefix=key))
        with (ep/"worker.log").open("x") as stream:
            result=subprocess.run([sys.executable,"-m","scripts.flexed_v8_row","worker",cfg["id"][4:],
                "--config",str(path),"--method",new],env={**os.environ,"FLEXED_V8_PARENT":str(os.getpid())},
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,timeout=cfg["deadline"]+210)
        if result.returncode:
            raise RuntimeError("Unsettled new worker. No automatic retry")
        seal(ep,cfg)
        g=read(ep/"grade.json")
        rows.append(g)
        summarize()
        print(new,g["strict"],g["failures"],g["sends"],g["elapsed_s"])


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("config",type=Path)
    ap.add_argument("--next-only",action="store_true")
    ap.add_argument("--reviewed-prefix",help="Exact previous seals and next arm printed by read-only reconciliation")
    args=ap.parse_args()
    reconcile(args.config,args.next_only,args.reviewed_prefix)
