"""Isolate each remaining registered motion measurement in its own ROS process.

Never start an existing cell or change the pre-registered design. One
separate recovery is eligible only for an entirely preflight startup
failure, with no recorded robot move, exposure, measurement or service.
"""
import fcntl
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

from scripts.flexed_v8_postpone_motion import ROOT,BASE,digest,read,write,verify,design,run

REG=ROOT/"registration.json"
BIND=ROOT/"supervisor.json"


def failure(folder):
    f=folder/"failure.json"
    row=read(f)
    for name,stamp in row["raw"].items():
        if digest(folder/name)!=stamp:
            raise ValueError("Changed failed run")
    return dict(retained=digest(f),kind=row["failure"],problem=row["message"])


def empty_boot(folder):
    err=(read(folder/"result.json").get("error") or {}).get("message")
    return bool(err=="ROS / RGB / LiDAR / external RGB not ready within startup timeout" and
         not (folder/"measurement.json").exists() and not (folder/"verified.json").exists() and
         not any((folder/"private/robot").glob("*")) and
         not any((folder/f).is_file() for f in ("sends.jsonl","model_calls.jsonl")))


def plan(r):
    items=[]
    for k in r["order"]:
        ep=ROOT/k
        if ep.exists() and (ep/"failure.json").exists() and empty_boot(ep):
            items.append(dict(cell=k,folder=k+"-boot2",reason="isolated after preflight failure",
                         original=failure(ep)))
        else:
            items.append(dict(cell=k,folder=k))
    return dict(items=items,supervisor=digest(Path(__file__)),registration=digest(REG),
                note="No replacement of an action or answer. Preserve every startup failure separately.")


def work(item,r):
    from scripts.flexed_v8_cpu import check
    name=item["cell"]
    c=r["groups"][name.split("-")[0]]
    ep=ROOT/item["folder"]
    if ep.exists():
        raise ValueError("Already started")
    check()
    run(ep,name,c)
    try:
        row=verify(ep,name,c)
    except Exception as ex:
        write(ep/"failure.json",dict(failure=type(ex).__name__,message=str(ex)[:160],
              raw={str(f.relative_to(ep)):digest(f) for f in ep.rglob("*") if f.is_file()}))
        raise
    write(ep/"verified.json",row)
    print("sealed",name,*(round(row[k],3) for k in ("total","active","wait","home")),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","run","worker","verify"))
    p.add_argument("--name")
    a=p.parse_args()
    r=design()
    if r!=read(REG):
        raise ValueError("Changed motion registration")
    if a.phase=="register":
        with (BASE/"service.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            write(BIND,plan(r))
        print(digest(BIND))
        return
    lock=read(BIND)
    if lock["supervisor"]!=digest(Path(__file__)) or lock["registration"]!=digest(REG):
        raise ValueError("Changed worker policy")
    if a.phase=="worker":
        entry,=[z for z in lock["items"] if z["folder"]==a.name]
        with (BASE/"service.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if "original" in entry and (not empty_boot(ROOT/entry["cell"]) or
                     entry["original"]!=failure(ROOT/entry["cell"])):
                raise ValueError("Invalid preflight exception")
            work(entry,r)
        return
    with (ROOT/"sequential.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows={}
        for item in lock["items"]:
            name=item["cell"]
            ep=ROOT/item["folder"]
            if not ep.exists() and a.phase=="run":
                print("starting",ep.name,flush=True)
                subprocess.run([sys.executable,"-m","scripts.flexed_v8_motion_workers","worker",
                       "--name",ep.name],check=True)
            if (ep/"failure.json").exists():
                rows[name]=failure(ep)
                continue
            row=read(ep/"verified.json")
            if a.phase=="verify" and verify(ep,name,r["groups"][name.split("-")[0]])!=row:
                raise ValueError("Changed measurement")
            rows[name]=row
        if list(rows)!=r["order"]:
            raise ValueError("Missing position")
        failures={z["cell"]:failure(ROOT/z["cell"]) for z in lock["items"] if "original" in z}
        out=dict(rows=rows,failed_starts=failures,registry=digest(REG),binding=digest(BIND),sends=0,scope=r["scope"])
        summary=ROOT/"isolated-summary.json"
        if not summary.exists() and a.phase=="run":
            write(summary,out)
        if read(summary)!=out:
            raise ValueError("Inconsistent result")
        for name,v in rows.items():
            print(name,v.get("total"),v.get("route",v.get("problem")))


if __name__=="__main__":
    main()
