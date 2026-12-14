"""Two calibration flights to check a previously unmeasured directed cost.

All four previously authorized camera positions are retained. Never issue
a semantic request. The rig is deliberately serial, keeping the complete
cost of the inter-ID motion, on a separate pressure-development world.
"""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from time import monotonic,sleep

from research.flexed_v8.history import digest
from research.flexed_v8.mobile_referee import geometry,close
from research.flexed_v8.referee import read,lines
from research.flexed_v8.leg_transfer import estimate
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_packet_replay import exposures,verified
from scripts.flexed_v8_release_order import legs

ROOT=BASE/"row-landing-move-01"
SITES=["S%d"%i for i in range(1,7)]


def design():
    ep=BASE/"row-pressure04"/"flexed"
    checked=verified(ep)
    path=ep.parent/"registration.json"
    reg=read(path)
    q=lines(checked("private/robot/model_calls.jsonl"))
    grants=[r for r in lines(checked("private/robot/scheduler.jsonl")) if r["event"]=="work-update"]
    if (read(checked("start.json"))["registration"]!=digest(path)
        or reg["config"]["calibration_cracks"]!=4 or reg["config"]["study"]!="development"
        or len(q)!=len(grants) or any(not r["on_order"] or not r["on_owed"] or not r["many_order"]
                                    for r in grants)):
        raise ValueError("Not an authorized motion calibration")
    granted=set()
    for a in q[:3]:
        photos=exposures(checked,a)
        for v in (a["output"].get("records") or []):
            k=v["object_id"]
            if v["facts"].get("cracked") is True and photos[v["evidence_image_id"]]["key"]==k:
                granted.add("D"+k[1:])
    clocks={a["input"]["geometry"]["station"]:
            a["return_monotonic_seconds"]-a["dispatched_monotonic_seconds"] for a in q[3:]}
    if (set(clocks)!=granted or len(q)!=7 or granted!={"D1","D4","D5","D6"}
            or any(a.get("error") for a in q) or any(not 0<t<=45 for t in clocks.values())):
        raise ValueError("Inconsistent paired timings")
    earlier=BASE/"row-dev17/registration.json"
    frozen=read(earlier)
    prior=Path(frozen["config"]["history"])
    if digest(prior)!=frozen["files"][str(prior)]:
        raise ValueError("Motion prior not frozen")
    h=read(prior)
    if any("row-pressure" in k for k in h["sources"]) or "D5>D1" in h["release_routes"]["6"]:
        raise ValueError("Already measured or overlapping")
    goals=reg["goals"]
    opt=frozen["config"]["policy"]
    forecast=estimate("D5","D1",SITES,goals,h,dict(opt,price_directed_parts=True))
    old=estimate("D5","D1",SITES,goals,h,opt)
    if not forecast or not forecast["stress_s"] or old["stress_s"] is not None:
        raise ValueError("Not a contrast for the new cost estimator")
    files=[Path(__file__),prior,path,earlier,ep/"digests.json",Path("scripts/flexed_v8_row.py"),
        Path("research/flexed_v8/leg_transfer.py"),Path("scripts/flexed_v8_release_order.py"),
        Path("research/flexed_v8/arrival.py"),Path("research/flexed_v8/mobile_referee.py"),
        Path("scripts/flexed_v8_cpu.py"),Path("experiments/task_attack_integrity/run.py")]
    return dict(files={str(p):digest(p) for p in files},world=reg["world"],settings=reg["settings"],fixture=4,
         clocks=clocks,release=q[2]["return_monotonic_seconds"]-q[2]["dispatched_monotonic_seconds"],
         order=["outward","inward"],ids={"inward":["D6","D4","D5","D1"],"outward":["D6","D4","D1","D5"]},
         before=old,forecast=forecast,criterion="Full D5 to D1 time <= registered empirical stress forecast.",
         scope="Only the directed cost is under test. Separate pressure camera calibration after timed "
               "release, all serial. No semantic grade, online claims or data added to ordinary history.")


def one(ep,reg,key):
    from scripts.flexed_v8_row import Flight
    from scripts.flexed_v8_cpu import command
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate
    def work(backend,unused,folder,event,timeout):
        start=monotonic()
        m=dict(complete=False,reads=[],sends=0)
        try:
            if geometry_hash(ep)!=reg["world"]:
                raise ValueError("Changed geometry")
            f=Flight(backend,folder,6,start+timeout)
            for k in SITES:
                f.move(k)
                f.photograph()
            m["last"]=monotonic()
            sleep(reg["release"])
            for k in reg["ids"][key]:
                f.move(k)
                f.photograph()
                m["reads"].append(monotonic())
                sleep(reg["clocks"][k])
            f.move("H")
            m.update(complete=f.active=="H",end=monotonic())
        except Exception as e:
            m.update(error=type(e).__name__,reason=str(e)[:150])
        write(ep/"measurement.json",m)
        return dict(outcome="incomplete",records=[],summary="Camera travel calibration only."),dict(
              calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-start)
    simulate(command(ep,reg["settings"],180),agent_runner=work,archive_external_rgb=False,
             clean_robot_effort="medium",clean_development_cracks=reg["fixture"])


def verify(ep,r,key):
    root=ep/"private/robot"
    file=root/"flight.jsonl"
    rows=lines(file)
    m=read(ep/"measurement.json")
    ids=r["ids"][key]
    shots=[v for v in rows if v["event"]=="camera_end"]
    moves=[v for v in rows if v["event"]=="move_start"]
    groups=geometry(ep,root)
    if (not m["complete"] or m["sends"] or any((root/f).exists() for f in ("model_calls.jsonl","sends.jsonl"))
          or [x["key"] for x in shots]!=SITES+ids or len(groups)!=10
          or any(not groups[v["name"]]["valid"] or groups[v["name"]]["sha256"]!=v["sha256"] for v in shots)
          or [v["key"] for v in moves if v["key"].startswith("D")]!=ids
          or min(v["t"] for v in moves if v["t"]>shots[5]["t"])<m["last"]+r["release"]
          or not close([v for v in rows if v["event"]=="move_end"][-1]["actual"],rows[0]["goals"]["H"])):
        raise ValueError("Unverified calibration")
    for i,k in enumerate(ids):
        finished=shots[6+i]["t"]
        nxt=next(v["t"] for v in moves if v["t"]>finished)
        if not finished<=m["reads"][i]<=nxt-r["clocks"][k]:
            raise ValueError("Changed serial timers")
    durations={a+">"+b:t for _,a,b,t,ok in legs(file,key)[0] if a[0]=="D" and b[0]=="D" and ok}
    if len(durations)!=3:
        raise ValueError("Missing directed transfer")
    return dict(durations=durations,valid=len(groups),path=[v["key"] for v in moves],files={
           str(p.relative_to(ep)):digest(p) for p in [ep/"measurement.json",file]+sorted(root.glob("onboard_*"))})


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("register","next","verify"))
    args=a.parse_args()
    r=design()
    file=ROOT/"registration.json"
    if args.mode=="register":
        ROOT.mkdir(exist_ok=False)
        write(file,r)
        print(digest(file),r["forecast"]["stress_s"])
        return
    if read(file)!=r:
        raise ValueError("Changed registration")
    out={}
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for key in r["order"]:
            ep=ROOT/key
            if not ep.exists() and args.mode=="next":
                from scripts.flexed_v8_cpu import check
                check()
                one(ep,r,key)
                result=verify(ep,r,key)
                write(ep/"verified.json",result)
                print(result["durations"],flush=True)
                return
            if not (ep/"verified.json").exists():
                raise ValueError("Unstarted or failed. Retain for review.")
            out[key]=read(ep/"verified.json")
            if args.mode=="verify" and out[key]!=verify(ep,r,key):
                raise ValueError("Measurement changed")
        if args.mode=="next":
            raise ValueError("No new position")
        actual=out["inward"]["durations"]["D5>D1"]
        v=dict(registration=digest(file),rows=out,actual=actual,stress=r["forecast"]["stress_s"],
              error=r["forecast"]["stress_s"]-actual,sends=0)
        if not (ROOT/"summary.json").exists():
            write(ROOT/"summary.json",v)
        elif read(ROOT/"summary.json")!=v:
            raise ValueError("Changed estimate check")
        print(v["actual"],v["stress"],v["error"])


if __name__=="__main__":
    main()
