"""Independent, one-use post-outage verification for the last unissued slot.

An authenticated model call is never used to test connectivity. This does
not modify the interrupted batch, retry a failed position or extend a cap.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import fcntl
import os
import subprocess
import sys

from scripts import flexed_v8_row as row
from scripts.flexed_v8_mobile_resume import review_key,terminal_timeout,verify_link
from scripts.flexed_v8_mission_run import labels
from scripts.flexed_v8_mission_protocol import (BASE,HOME,PLACES,study,path,registered,
        blocked_prior,positions,admission,read,write,digest)
from scripts.flexed_v8_report import check_attempts
from research.flexed_v8.referee import lines
from research.flexed_v8.service_exposure import issue_class

PREFIX="77281889b202a3811b6dec2db81d541ca9730d51e63a381e3632f0acc22f3492"
RULE="ebb9b8f1094f09a9e196e300f0d777b0e2e14877409fa7c4c90cbfa69b22e33d"
STEPS=tuple(HOME/("link-%d.json"%i) for i in (1,2))
LAST=(97,"typefly")


def verify_state(rows):
    info=admission(rows)
    if (not info["admitted"] or info["used"]!=1116 or info["sealed"]!=11
            or info["upcoming"]!=LAST+("new",0) or info["required"]!=14):
        raise ValueError("Only the initial, unused final position")


def inspected():
    if digest(Path("docs/FLEXED_V8_MISSION_INTERRUPTION.md"))!=RULE:
        raise ValueError("Changed review")
    blocked_prior()
    registered()
    verify_state(list(positions()))
    ends=[]
    keys=[]
    with labels():
        for n in PLACES:
            cfg=study(n)
            folder=BASE/cfg["id"]
            reg=digest(folder/"registration.json")
            for m in cfg["order"]:
                ep=folder/m
                if (n,m)==LAST:
                    if ep.exists():
                        raise ValueError("Already started")
                    continue
                row.seal(ep,cfg)
                if read(ep/"start.json")["registration"]!=reg:
                    raise ValueError("Another runtime")
                g=read(ep/"grade.json")
                sends=lines(ep/"private/robot/sends.jsonl")
                calls=lines(ep/"private/robot/model_calls.jsonl")
                check_attempts(sends,calls,cfg["per_arm"])
                if (len(sends)!=g["sends"] or any(s["limit"]!=14 for s in sends)
                        or any(c["model"]!=cfg["model"] or c["reasoning_effort"]!=cfg["effort"]
                               for c in calls)):
                    raise ValueError("Different registration or account of attempts")
                result=read(ep/"result.json")
                if n!=LAST[0]:
                    if (not g["strict"] or result.get("external") or result.get("error") or
                            any(c.get("error") for c in calls)):
                        raise ValueError("Unreviewed previous interruption")
                    continue
                if (not terminal_timeout(result,calls,len(sends),cfg["per_request"])
                        or issue_class(calls[-1])!="no-connection"
                        or set(calls[-1]["connection_phase_seconds"])!={"connecting"}
                        or g["strict"] or g["restricted_s"]!=cfg["deadline"] or
                        "timeout" not in g["failures"] or "attempt-ledger" in g["failures"]):
                    raise ValueError("Not the reviewed pre-submission failure")
                ends.append((len(sends),calls[-1]["return_monotonic_seconds"]))
                keys.append((m,digest(ep/"digests.json")))
    if (review_key(reg,keys,LAST[1])!=PREFIX or [x for x,y in ends]!=[2,2,1]
            or monotonic()-ends[-1][1]<300):
        raise ValueError("Unreviewed prefix or no cooldown")
    return reg,ends[-1][1]


def local_plan():
    from scripts.flexed_v8_online import MODEL
    from uav_bridge.chatgpt_auth import CredentialStore
    store=CredentialStore(directory=Path.home()/"uav/Diff-VLA/.runtime/chatgpt")
    s=store.status()
    if (s.get("error") or not s.get("signed_in") or not s.get("plan_usage_enabled")
           or not s.get("access_token_valid") or MODEL!=study(LAST[0])["model"]
           or not store.is_model_available(MODEL)):
        raise RuntimeError("Existing service or model is not confirmed")


def confirmed(d,after,now,build):
    if (d.get("prefix")!=PREFIX or d.get("build")!=build or not d.get("ok")
            or not after<=d["start"]<=d["end"]<=now or len(d["links"])!=2
            or any(v["anonymous_head"]!=401 or not 0<v["elapsed_s"]<=8 for v in d["links"])):
        raise ValueError("Unconfirmed service check")
    return d["end"]


def health(i,after,build):
    out=STEPS[i]
    if out.exists() or monotonic()<after:
        raise RuntimeError("Missing delay or review already recorded")
    v=dict(start=monotonic(),build=build,links=[],prefix=PREFIX,ok=False)
    try:
        local_plan()
        for _ in range(2):
            v["links"].append(verify_link())
        v["ok"]=True
    finally:
        v["end"]=monotonic()
        write(out,v)
        print("record",i+1,v["ok"],len(v["links"]),digest(out),flush=True)


def check(mode,review=None,proofs=()):
    row.check()
    with (BASE/"service.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg,t=inspected()
        build=digest(Path(__file__))
        if mode=="one":
            return health(0,t+300,build)
        earlier=confirmed(read(STEPS[0]),t+300,monotonic(),build)
        if mode=="two":
            return health(1,earlier+120,build)
        now=monotonic()
        recent=confirmed(read(STEPS[1]),earlier+120,now,build)
        if (mode!="final" or review!=PREFIX or list(proofs)!=[digest(p) for p in STEPS]
                or now-recent>600):
            raise RuntimeError("Require the reviewed receipts")
        local_plan()
        ok=verify_link()
        n,m=LAST
        cfg=study(n)
        from scripts.flexed_v8_field_protocol import allow
        allow(cfg,m)
        ep=BASE/cfg["id"]/m
        ep.mkdir()
        write(ep/"start.json",dict(parent=os.getpid(),registration=reg,supervisor=build,
              reviewed_prefix=PREFIX,link_check=ok,recovery_receipts=list(proofs)))
        with (ep/"worker.log").open("x") as stream:
            status=subprocess.run([sys.executable,"-m","scripts.flexed_v8_row","worker",
                  cfg["id"][4:],"--config",str(path(n)),"--method",m],
                  env={**os.environ,"FLEXED_V8_PARENT":str(os.getpid())},stdout=stream,
                  stderr=subprocess.STDOUT,timeout=cfg["deadline"]+210,start_new_session=True)
        if status.returncode:
            raise RuntimeError("Inspect last position, no second start")
        with labels():
            row.seal(ep,cfg)
        g=read(ep/"grade.json")
        print(m,g["strict"],g["sends"],g["elapsed_s"],g["failures"],flush=True)
        print(admission(list(positions())))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("one","two","final"))
    p.add_argument("--prefix")
    p.add_argument("--receipts",nargs=2)
    a=p.parse_args()
    check(a.mode,a.prefix,a.receipts or ())
