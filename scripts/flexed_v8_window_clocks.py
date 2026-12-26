"""Measure adjacent intervention legs at a fixed set of existing CPU worlds."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.flexed_v8_connector_clocks import (BASE,RIG,REGISTER,SEAL,REG,digest,read,write,
         independent,key,overlaid,problem,inspect,run)
from scripts.flexed_v8_width_support import calibrated

HERE=BASE/"window-clocks-01"
REGISTRATION=HERE/"registration.json"
CONNECTORS="1dfb4b9e78be33ba42059aa0b9764aa25d5955d23a1ab1330dc55f7c172f8391"
ROUTES={"warehouse":"S1 S2 D1 S3 D2 S4 H","campus":"S1 D1 S2 D1 S3 D2 S3 D2 S4 H",
        "equipment":"S1 S2 D1 S3 D2 S4 S3 D3 S4 H"}


def needed(index):
    for scene in sorted(ROUTES):
        for i in range(1,4):
            s,d,near,far="S%d"%i,"D%d"%i,"S%d"%(i+1),"S%d"%(i+2)
            for a,b in ((s,d),(d,near),(near,d),(d,far)):
                if b!="S5" and index.get((scene,"move",a,b),{}).get("layouts",0)<4:
                    yield scene,a,b


def design():
    before=read(REGISTER)
    if digest(RIG/"summary.json")!=CONNECTORS or before["panel"]!=SEAL:
        raise ValueError("Different shared body panel")
    portfolio=calibrated()
    extra=sorted(needed({key(v):v for v in portfolio}))
    covered={(s,a,b) for s,r in ROUTES.items() for a,b in zip(["H"]+r.split(),r.split())}
    if len(extra)!=16 or set(extra)-covered:
        raise ValueError("Unexpected coverage of the declared local changes")
    cases={n:dict(v,route=ROUTES[v["scene"]].split()) for n,v in before["cases"].items()}
    sources=[Path("scripts/flexed_v8_"+n+".py") for n in ("window_clocks","width_support","calibrated_follow")]
    sources+=list(map(Path,before["files"]))
    sources.append(Path("docs/FLEXED_V8_WINDOWS_PROTOCOL.md"))
    return dict(calls=0,connectors=CONNECTORS,previous=digest(REGISTER),
           union=[list(k) for k in extra],order=before["order"],cases=cases,
           files={str(p):digest(p) for p in sources})


def worker(plan,n):
    from scripts.flexed_v8_cpu import check
    case=plan["cases"][n]
    home=HERE/n
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if home.exists() or not all(any((HERE/k/f).is_file() for f in ("verified.json","failure.json"))
                                  for k in plan["order"][:plan["order"].index(n)]):
            raise ValueError("Duplicate or out-of-order simulation")
        if shutil.disk_usage(HERE).free<1000*1024**2:
            raise RuntimeError("Low disk space")
        check()
        home.mkdir()
        try:
            run(home,case)
            result=inspect(home,case)
        except Exception as e:
            write(home/"failure.json",problem(home,e))
            print("retained failure",n,type(e).__name__,str(e)[:160],flush=True)
            return
        write(home/"verified.json",result)
        print("verified",n,len(result["legs"]),round(result["total"],4),flush=True)


def audit(plan):
    out={}
    for n in plan["order"]:
        home=HERE/n
        if (home/"failure.json").exists():
            error=read(home/"failure.json")
            if error["files"]!=problem(home,ValueError())["files"]:
                raise ValueError("Changed retained failure")
            out[n]=error
        else:
            row=inspect(home,plan["cases"][n])
            if row!=read(home/"verified.json"):
                raise ValueError("Unsealed movement")
            out[n]=row
    return dict(registration=digest(REGISTRATION),calls=0,rows=out)


def extra_clocks():
    plan=read(REGISTRATION)
    result=audit(plan)
    if (read(HERE/"summary.json")!=result or plan["connectors"]!=CONNECTORS
            or any("failure" in v for v in result["rows"].values())):
        raise ValueError("Incomplete or changed calibration")
    targets={tuple(t) for t in plan["union"]}
    raw={}
    for name,r in result["rows"].items():
        scene=plan["cases"][name]["scene"]
        raw[name]=dict(scene=scene,calls=0,intervals=[dict(e,kind="move",circuit=1)
                  for e in r["legs"] if (scene,e["source"],e["target"]) in targets])
    new=list(independent(raw))
    if len(new)!=16 or any(v["layouts"]!=4 for v in new):
        raise ValueError("Missing directed motion")
    return new


def platform():
    return overlaid(calibrated(),extra_clocks(),"backfill")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cmd",choices=("register","run","worker","verify"))
    p.add_argument("--case")
    p.add_argument("--retain-failure",action="append",default=[])
    a=p.parse_args()
    plan=design()
    if a.cmd=="register":
        HERE.mkdir(exist_ok=False)
        write(REGISTRATION,plan)
        print(digest(REGISTRATION),len(plan["union"]))
    else:
        if read(REGISTRATION)!=plan:
            raise ValueError("Changed calibration inputs")
        if a.cmd=="worker":
            worker(plan,a.case)
        else:
            if a.cmd=="run":
                with (HERE/"serial.lock").open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    for n in plan["order"]:
                        home=HERE/n
                        if not home.exists():
                            subprocess.run([sys.executable,"-m","scripts.flexed_v8_window_clocks",
                                            "worker","--case",n],check=True)
                        if (home/"failure.json").is_file() and digest(home/"failure.json") in a.retain_failure:
                            continue
                        if not (home/"verified.json").is_file():
                            raise ValueError("Review failure before the next world")
            results=audit(plan)
            path=HERE/"summary.json"
            if a.cmd=="run" and not path.exists():
                write(path,results)
            print("verified clocks",len(extra_clocks()))
