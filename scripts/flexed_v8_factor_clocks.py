"""The two additional campus segments for same-certificate controls, CPU simulation only."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import fcntl
import os
import subprocess
import sys

from scripts import flexed_v8_window_clocks as rig
from scripts.flexed_v8_factors import FIRST

ROOT=rig.BASE/"factor-clocks-01"
REG=ROOT/"registration.json"
EXTRA="1b74cf3954e32cec1426d4ca652877c4eb3936e2735d0c9dd85d04abec4d41bb"
LOCK="c5979dee19c66f1c9b31b0698f48b97cec62d506beaa89104360951b4ad4d98c"
EDGES=(("S3","D1"),("S1","H"))


def register():
    p=Path("docs/FLEXED_V8_FACTOR_CLOCKS.md")
    index=rig.read(rig.REGISTRATION)
    if rig.digest(p)!=LOCK or any(rig.digest(Path(k))!=v for k,v in index["files"].items()):
        raise ValueError("Different body or proposal")
    for filename,checksum in (("extra01.jsonl",EXTRA),("grid01.jsonl",FIRST)):
        if rig.digest(rig.BASE/"integrated-01"/filename)!=checksum:
            raise ValueError("Changed development panel")
    keys=[n for n in index["order"] if index["cases"][n]["scene"]=="campus"]
    if len(keys)!=4:
        raise ValueError("Incomplete independent campus support")
    cases={n:dict(index["cases"][n],route="S2 S1 S3 D1 S2 D2 S1 H".split()) for n in keys}
    files=dict(index["files"],**{str(k):rig.digest(k) for k in
                                  (p,Path("scripts/flexed_v8_factor_clocks.py"))})
    return dict(calls=0,previous=rig.digest(rig.REGISTRATION),order=keys,cases=cases,files=files,
                panel=[FIRST,EXTRA],edges=[list(x) for x in EDGES])


def validated():
    plan=register()
    if rig.read(REG)!=plan:
        raise ValueError("Changed registration")
    return plan


def inspect(plan):
    with patch.object(rig,"HERE",ROOT),patch.object(rig,"REGISTRATION",REG):
        return rig.audit(plan)


def extra():
    plan=validated()
    result=inspect(plan)
    if result!=rig.read(ROOT/"summary.json") or any("failure" in r for r in result["rows"].values()):
        raise ValueError("Incomplete four-layout validation")
    rows={n:dict(scene="campus",calls=0,intervals=[dict(v,kind="move",circuit=1) for v in row["legs"]
                 if (v["source"],v["target"]) in EDGES]) for n,row in result["rows"].items()}
    clocks=list(rig.independent(rows))
    if len(clocks)!=2 or any(x["layouts"]!=4 or x["trips"]!=4 for x in clocks):
        raise ValueError("Not all directional support is present")
    return clocks


def run(plan):
    with (ROOT/"serial.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for n in plan["order"]:
            home=ROOT/n
            if not home.exists():
                subprocess.run([sys.executable,"-m","scripts.flexed_v8_factor_clocks",
                                "worker","--case",n],check=True)
            if not (home/"verified.json").exists() and not (home/"movement.json").exists():
                raise ValueError("Review failure before the next world")
        closed=inspect(plan)
        path=ROOT/"summary.json"
        if not path.exists():
            rig.write(path,closed)
        if rig.read(path)!=closed:
            raise ValueError("Changed execution clock")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=("register","run","worker","verify"))
    p.add_argument("--case")
    a=p.parse_args()
    if a.action=="register":
        plan=register()
        ROOT.mkdir(exist_ok=False)
        rig.write(REG,plan)
        print(rig.digest(REG),plan["order"])
    elif a.action=="worker":
        if (os.getenv("ROS_MASTER_URI")!="http://127.0.0.1:11962" or
           os.getenv("GAZEBO_MASTER_URI")!="http://127.0.0.1:11963" or os.getenv("VLA_MODE")!="gazebo"):
            raise ValueError("Isolated local simulator required")
        plan=validated()
        if a.case not in plan["order"]:
            raise ValueError("Outside registered panel")
        with patch.object(rig,"HERE",ROOT):
            rig.worker(plan,a.case)
    else:
        if a.action=="run":
            run(validated())
        print(extra())
