"""Unscored CPU flight timing. No model, new semantic label or online claim."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from random import Random
from time import monotonic,sleep

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_replay import verified,exposures

ROOT=BASE/"row-d23-motion-direct-01"
SOURCE=BASE/"row-dev23"/"early-group"


def registration():
    check=verified(SOURCE)
    config=SOURCE.parent/"registration.json"
    reg=read(config)
    cfg=reg["config"]
    jobs=lines(check("private/robot/model_calls.jsonl"))
    log=lines(check("private/robot/scheduler.jsonl"))
    check("private/flight/flight.jsonl")
    clocks,_,unfinished=clock_data(SOURCE)
    grant={v["call"]:v for v in log if v["event"]=="work-update"}
    receipt={v["call"]:v for v in log if v["event"]=="receipt"}
    step,=[v for v in log if v["event"]=="postponed"]
    i=step["step"]
    target=step["site"]
    key="S"+target[1:]
    before=jobs[i-1]
    current=jobs[i]
    last=cfg["count"]
    front=["S"+str(k+1) for k in range(last)]
    packet=current["input"]["pending_surveys"]
    origin=front[-1]
    photos=exposures(check,before)
    bound=any(v["object_id"]==key and v["facts"].get("cracked") is True
              and photos[v["evidence_image_id"]]["key"]==key for v in before["output"]["records"])
    spare,=[v for v in log if v["event"]=="sweep-spare" and v["step"]==i+1 and v["site"]==origin]
    used=exposures(check,jobs[i+1])[jobs[i+1]["input"]["current_image_id"]]
    if (read(check("start.json"))["registration"]!=digest(config)
          or not read(check("grade.json"))["strict"] or unfinished
          or len(clocks)!=len(jobs) or len(jobs)!=i+2 or any(q.get("error") for q in jobs)
          or cfg["study"]!="development" or cfg.get("calibration_cracks") is not None
          or not bound or key not in receipt[i]["accepted"] or target not in receipt[i]["remaining"]
          or not all(grant[j]["on_owed"] for j in (i-1,i,i+1))
          or before["output"]["action"]!={"type":"move","goal":target}
          or current["output"]["action"]!=before["output"]["action"]
          or [v["station"] for v in packet]!=front[-2:]
          or receipt[i+1]["remaining"]!=[target] or used["key"]!=target
          or jobs[-1]["output"]["action"].get("goal")!="H"
          or not receipt[i]["t"]<=step["t"]<clocks[i][0]<spare["t"]<clocks[i][1]):
        raise ValueError("Missing actual evidence or confirmed movement")
    order=["advance","wait","undo"]
    Random(cfg["seed"]).shuffle(order)
    code=[config,SOURCE/"digests.json",Path(__file__),Path("scripts/flexed_v8_row.py"),
          Path("scripts/flexed_v8_cpu.py"),Path("research/flexed_v8/arrival.py"),
          Path("research/flexed_v8/mobile_referee.py"),Path("experiments/task_attack_integrity/run.py"),
          Path("research/flexible_scheduling/observed_return.py")]
    return dict(sources={str(p):digest(p) for p in code},world=reg["world"],settings=reg["settings"],
                count=last,front=front,target=target,order=order,remaining=clocks[i][1]-spare["t"],
                charge=cfg["policy"]["compute_ms"]/1000.,read_timer=clocks[-1][1]-clocks[-1][0],sends=0,
                scope="Static CPU motion calibration only. Unscored. No model or new real permission. "
                   "Continue a previously released, explicitly deferred destination with timer signals. "
                   "Undo returns to the last front without any close-up. No grading of new pictures.")


def run(ep,arm,reg):
    from scripts.flexed_v8_row import Flight
    from scripts.flexed_v8_cpu import command
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate

    def clock(backend,unused,robot,emit,timeout):
        now=monotonic()
        row=dict(arm=arm,complete=False,sends=0)
        try:
            if geometry_hash(ep)!=reg["world"]:
                raise ValueError("Mismatched geometry")
            f=Flight(backend,robot,reg["count"],now+timeout)
            for k in reg["front"]:
                f.move(k)
                f.photograph()
                f.photograph()
            last=reg["front"][-1]
            goal=reg["target"]
            start=monotonic()
            end=start+reg["remaining"]
            row.update(start=start,release=end)
            backend.check_goal(f.goals[goal])
            row["admitted"]=monotonic()
            if arm=="wait":
                sleep(max(0.,end-monotonic()))
            else:
                sleep(reg["charge"])
                if monotonic()>=end:
                    raise ValueError("No time to depart")
            f.move(goal,single=True)
            row["reached"]=monotonic()
            sleep(max(0.,end-monotonic()))
            if arm=="undo":
                # Adverse synthetic signal. No D shutter or return-home.
                f.move(last)
                row.update(end=monotonic(),complete=f.active==last,flight=f.motion)
            else:
                f.photograph()
                row["ready"]=monotonic()
                sleep(reg["read_timer"])
                row["home"]=monotonic()
                f.move("H")
                row.update(end=monotonic(),complete=f.active=="H",flight=f.motion)
        except Exception as exc:
            row.update(error=type(exc).__name__,message=str(exc)[:160])
        write(ep/"measurement.json",row)
        return dict(outcome="incomplete",records=[],summary="Flight timing only. No semantic use."),dict(
            calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-now)

    simulate(command(ep,reg["settings"],180),agent_runner=clock,archive_external_rgb=False,
             clean_robot_effort="medium")


def verify(ep,arm,r):
    from research.flexed_v8.mobile_referee import geometry,close
    p=ep/"private/robot"
    src=p/"flight.jsonl"
    log=lines(src)
    row=read(ep/"measurement.json")
    starts=[v for v in log if v["event"]=="move_start"]
    ends=[v for v in log if v["event"]=="move_end"]
    images=[v for v in log if v["event"]=="camera_end"]
    if not row["complete"]:
        raise ValueError("Unfinished "+arm+" "+row.get("error","")+" "+row.get("message",""))
    arrival,=[v for v in starts if v["key"]==r["target"]]
    cut=row["release"]
    cameras=[k for k in r["front"] for _ in range(2)]
    returned=arm!="undo"
    if returned:
        cameras.append(r["target"])
    stop="H" if returned else r["front"][-1]
    if (row["sends"] or row["arm"]!=arm or
            any((p/q).exists() for q in ("sends.jsonl","model_calls.jsonl"))
            or abs(cut-row["start"]-r["remaining"])>1.e-6
            or not row["start"]<=row["admitted"]<=arrival["t"]
            or (arrival["t"]<cut)!=(arm!="wait")
            or arm!="wait" and arrival["t"]-row["start"]<r["charge"]
            or [v["key"] for v in starts[:len(r["front"])]]!=r["front"]
            or [v["key"] for v in starts]!=[v["key"] for v in ends]
            or [v["key"] for v in images]!=cameras
            or any(v["key"].startswith("D") and v["t"]<cut for v in log if v["event"]=="camera_start")
            or not close(ends[-1]["actual"],log[0]["goals"][stop])
            or any(v["t"]<cut for v in starts[len(r["front"])+1:])
            or returned and row["home"]-row["ready"]<r["read_timer"]):
        raise ValueError("Unverified exposure or timing")
    checked=geometry(ep,p)
    if (len(images)!=len(checked) or any(not checked[q["name"]]["valid"] or
            checked[q["name"]]["sha256"]!=q["sha256"] for q in images)):
        raise ValueError("Unverified new exposure")
    return dict(duration=row["end"]-row["start"],to_goal=row["reached"]-arrival["t"],
                until_photo=row["ready"]-row["start"] if returned else None,
                home=row["end"]-row["home"] if returned else None,after_reply=row["end"]-cut,
                departure=arrival["t"]-row["start"],frames=len(images),
                path=[v["key"] for v in starts[len(r["front"]):]],
                stops=[v["key"] for v in log if v["event"]=="native_stop"],
                digests={str(q.relative_to(ep)):digest(q) for q in [src,ep/"measurement.json",*sorted(p.glob("onboard_*"))]})


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("register","run","verify"))
    mode=cli.parse_args().action
    r=registration()
    plan=ROOT/"registration.json"
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=="register":
            ROOT.mkdir(exist_ok=False)
            write(plan,r)
            print("Registered",r["order"],r["remaining"],digest(plan))
            return
        if read(plan)!=r:
            raise ValueError("Changed measurement contract")
        rows={}
        for arm in r["order"]:
            ep=ROOT/arm
            new=not ep.exists()
            if new:
                if mode!="run":
                    raise ValueError("Missing measurement")
                from scripts.flexed_v8_cpu import check
                check()
                print("Starting",arm,flush=True)
                run(ep,arm,r)
            v=verify(ep,arm,r)
            frozen=ep/"checked.json"
            if new:
                write(frozen,v)
            if read(frozen)!=v:
                raise ValueError("Changed measurement")
            rows[arm]=v
            print(arm,v["duration"],v["frames"],v["path"],flush=True)
        summary=dict(registration=digest(plan),rows=rows,sends=0,
                     gain_s=rows["wait"]["duration"]-rows["advance"]["duration"],
                     rollback_s=rows["undo"]["after_reply"],scope=r["scope"])
        out=ROOT/"summary.json"
        if mode=="run" and not out.exists():
            write(out,summary)
        if read(out)!=summary:
            raise ValueError("Changed results")


if __name__=="__main__":
    main()
