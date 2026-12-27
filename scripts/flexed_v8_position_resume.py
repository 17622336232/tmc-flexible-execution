"""Keep failed routes and verify ROS process-exit appends byte for byte."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import fcntl
import subprocess
import sys

from scripts.flexed_v8_position_clocks import HOME,REG,register,audit,rig

LOG="private/roslog/diff_vla_bridge.log"


def shutdown_prefix(data,stamp):
    # rospy may append its atexit message after the worker records a failure.
    # Recover only the exact former byte length; never truncate any file.
    marker=b"[rospy.core][INFO]"
    offset=data.rfind(marker)
    if (offset<=0 or b"signal_shutdown [atexit]" not in data[offset:].splitlines()[0] or
            sha256(data[:offset]).hexdigest()!=stamp):
        raise ValueError("ROS change beyond an exit-only append")
    return offset


def retained(home):
    failure=rig.read(home/"failure.json")
    old=failure["files"]
    current=rig.problem(home,ValueError())["files"]
    changed={k for k in set(old)|set(current) if old.get(k)!=current.get(k)}
    if changed:
        if changed!={LOG} or LOG not in old or LOG not in current:
            raise ValueError("Unexpected changed evidence")
        raw=(home/LOG).read_bytes()
        before=shutdown_prefix(raw,old[LOG])
        failure=dict(failure,exit_log=dict(before=before,after=len(raw),sha256=current[LOG]))
    if not (home/"movement.json").exists() or rig.read(home/"movement.json")["calls"]:
        raise ValueError("Check initialization before continuing")
    return failure


def collect(plan,run):
    if plan!=register() or rig.read(REG)!=plan:
        raise ValueError("Different worker or registered inputs")
    entries={}
    with (HOME/"serial.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in plan["order"]:
            home=HOME/name
            if not home.exists() and run:
                subprocess.run([sys.executable,"-m","scripts.flexed_v8_position_clocks","worker",
                                "--case",name],check=True)
            if (home/"failure.json").is_file():
                entries[name]=retained(home)
                print(name,"retained failure",flush=True)
            else:
                record=audit(home,plan["cases"][name])
                if record!=rig.read(home/"verified.json"):
                    raise ValueError("Inconsistent clock")
                entries[name]=record
    result=dict(calls=0,registration=rig.digest(REG),rows=entries)
    path=HOME/"closed.json"
    if run and not path.exists():
        rig.write(path,result)
    if path.exists() and rig.read(path)!=result:
        raise ValueError("Closed result changed")
    return result


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",action="store_true")
    rows=collect(rig.read(REG),p.parse_args().run)["rows"]
    print(len(rows),"valid",sum("failure" not in v for v in rows.values()))
