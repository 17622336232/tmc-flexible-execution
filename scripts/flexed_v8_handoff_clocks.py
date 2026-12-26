"""Backfill only missing or thin physical edges of the late-offer comparison."""
from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from scripts import flexed_v8_window_clocks as rig
from scripts.flexed_v8_window_clocks import BASE,digest,read,write,platform,overlaid,independent

HERE=BASE/"handoff-clocks-01"
REG=HERE/"registration.json"
RAW=BASE/"residual-01/obligations01.jsonl"
SEAL="4e5d683e6160864a130e8380cf6bb04a7a5dd72746b3ad00ae393a462ca3e3b1"
OLD="c0a293d0714f9476a343a74b31cb23616aceea97108999efca6714decadb5a71"
ROUTE="D1 D2 S2 D3 S3 D4 S4 S3 D4 S3 S2 S3 D4 S2 S3 S4 S2 H".split()


def design():
    q=read(rig.REGISTRATION)
    if digest(rig.HERE/"summary.json")!=OLD or digest(RAW)!=SEAL:
        raise ValueError("Changed connectors or initial paired flights")
    logs=[json.loads(s) for s in RAW.read_text().splitlines()]
    if len(logs)!=720 or not all(r["complete"] for r in logs):
        raise ValueError("Missing intervention")
    existing={(v["source"],v["target"]) for v in platform() if v["kind"]=="move"
              and v["scene"]=="campus" and v["layouts"]>=4}
    missing={k for r in logs for k in zip(["H"]+r["legs"],r["legs"])}-existing
    if len(missing)!=12 or missing-set(zip(["H"]+ROUTE,ROUTE)):
        raise ValueError("Connector set changed")
    cases={k:dict(q["cases"][k],route=ROUTE) for k in q["order"] if q["cases"][k]["scene"]=="campus"}
    files=[Path(k) for k in q["files"]]+[Path("scripts/flexed_v8_handoff_clocks.py"),
                                           Path("docs/FLEXED_V8_HANDOFF_PROTOCOL.md")]
    if len(cases)!=4 or any(digest(Path(f))!=sha for f,sha in q["files"].items()):
        raise ValueError("Different physical protocol")
    return dict(calls=0,series=SEAL,previous=OLD,order=list(cases),cases=cases,
                union=[list(k) for k in sorted(missing)],files={str(p):digest(p) for p in files})


def audit(plan):
    with patch.multiple(rig,HERE=HERE,REGISTRATION=REG):
        return rig.audit(plan)


def records():
    plan=read(REG)
    result=audit(plan)
    if (read(HERE/"summary.json")!=result or plan["series"]!=SEAL or plan["previous"]!=OLD
            or any("failure" in v for v in result["rows"].values())):
        raise ValueError("Unresolved physical source")
    wanted={tuple(k) for k in plan["union"]}
    samples={name:dict(scene="campus",calls=0,intervals=[dict(v,kind="move",circuit=1)
                    for v in r["legs"] if (v["source"],v["target"]) in wanted])
                    for name,r in result["rows"].items()}
    data=list(independent(samples))
    if len(data)!=12 or any(v["layouts"]!=4 for v in data):
        raise ValueError("Unverified directed motion")
    return data


def augmented():
    return overlaid(platform(),records(),"backfill")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=["register","worker","run","verify"])
    p.add_argument("--case")
    p.add_argument("--retain-failure",action="append",default=[])
    args=p.parse_args()
    plan=design()
    if args.action=="register":
        HERE.mkdir(exist_ok=False)
        write(REG,plan)
        print(digest(REG),plan["union"])
    elif plan!=read(REG):
        raise ValueError("Enrollment changed")
    elif args.action=="worker":
        with patch.multiple(rig,HERE=HERE,REGISTRATION=REG):
            rig.worker(plan,args.case)
    else:
        if args.action=="run":
            with (HERE/"serial.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                for n in plan["order"]:
                    home=HERE/n
                    if not home.exists():
                        subprocess.run([sys.executable,"-m","scripts.flexed_v8_handoff_clocks",
                                        "worker","--case",n],check=True)
                    if (home/"failure.json").is_file() and digest(home/"failure.json") in args.retain_failure:
                        continue
                    if not (home/"verified.json").is_file():
                        raise ValueError("Retain and inspect interruption before any new world")
                if not (HERE/"summary.json").exists():
                    write(HERE/"summary.json",audit(plan))
        print("verified directions",len(records()))
