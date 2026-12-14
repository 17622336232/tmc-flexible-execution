"""Two local CPU motion clocks at a confirmed, nonterminal repeated visit.

A previously released image was already sent. Measure both end poses
at the actual next command. No model client, invented reply or new score.
"""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data
from scripts.flexed_v8_pending_coverage import scan

ROOT=BASE/"row-p05-retake-01"


def design():
    ep=BASE/"row-pressure05"/"flexed"
    reg=ep.parent/"registration.json"
    data=read(reg)
    cfg=data["config"]
    if not audit(ep,cfg)["passed"] or cfg["study"]!="development":
        raise ValueError("Wrong timing reference")
    _,hits=scan(ep)
    cut,=[p for p in hits if p["target"].startswith("D") and len(p["remaining_before"])>2]
    if (not cut["allowed"] or not cut["judged"] or not cut["complete"]
            or cut["cited"]["source"] not in cut["attached"]
            or cut["cited"]["exposure"] not in cut["previous_exposures"] or not cut["later_exposures"]):
        raise ValueError("Missing proof of an actual repeated visit")
    reply=lines(ep/"private/robot/model_calls.jsonl")[cut["call"]-1]
    actual=reply["output"]["action"]
    if (actual["type"]!="move" or actual["goal"] not in cut["remaining"]
            or actual["goal"] not in cut["remaining_before"] or cut["target"] in cut["remaining"]):
        raise ValueError("Only a next station already cleared before the decision")
    a=reply["dispatched_monotonic_seconds"]
    z=reply["return_monotonic_seconds"]
    events=lines(ep/"private/flight/flight.jsonl")
    prefix=[v["key"] for v in events if v["event"]=="move_end" and v["t"]<a
            and v["key"][0] in "SD"]
    route=[v["key"] for v in events if v["event"]=="move_end" and v["t"]<a]
    if prefix[-1]!=cut["at"] or cut["target"] not in prefix or not 0<z-a<=cfg["per_request"]:
        raise ValueError("Unmatched start")
    next_move=next(v for v in events if v["event"]=="move_end" and v["key"]==actual["goal"] and v["t"]>z)
    files=[Path(__file__),Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_pending_coverage.py"),
           Path("scripts/flexed_v8_cpu.py"),Path("research/flexed_v8/arrival.py"),
           reg,ep/"digests.json",Path("experiments/task_attack_integrity/run.py")]
    return dict(world=data["world"],settings=data["settings"],fixture=cfg["calibration_cracks"],
                prefix=prefix,path=route,site=cut["target"],origin=cut["at"],timer=z-a,step=cut["call"],
                actual_arrival_s=next_move["t"]-a,destination=actual["goal"],order=["hold","repeat"],
                source={str(f):digest(f) for f in files},sends=0,
                scope="Local motion rig. Same public sequence and elapsed service, through arrival at the "
                      "actual next pose. Do not use second-run pixels or the archived answer as a new decision.")


def one(mode,reg):
    from scripts.flexed_v8_row import Flight
    from scripts.flexed_v8_cpu import command
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate
    root=ROOT/mode
    def run(backend,unused,robot,emit,timeout):
        if geometry_hash(root)!=reg["world"]:
            raise ValueError("Different registered world")
        t=monotonic()
        info=dict(complete=False,mode=mode,sends=0)
        try:
            flight=Flight(backend,robot,6,t+timeout)
            for k in reg["prefix"]:
                flight.move(k)
            if flight.active!=reg["origin"]:
                raise ValueError("Different starting pose")
            begin=monotonic()
            due=begin+reg["timer"]
            info.update(begin=begin,due=due)
            if mode=="repeat":
                flight.move(reg["site"],single=True)
                info["photo"]=flight.photograph()
                info["ready"]=monotonic()
            sleep(max(0.,due-monotonic()))
            info["released"]=monotonic()
            flight.move(reg["destination"])
            info.update(complete=flight.active==reg["destination"],end=monotonic())
        except Exception as err:
            info.update(error=type(err).__name__,reason=str(err)[:130])
        write(root/"measurement.json",info)
        return dict(outcome="incomplete",records=[],summary="Motion timing only."),dict(
                calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-t)
    simulate(command(root,reg["settings"],180),agent_runner=run,archive_external_rgb=False,
             clean_robot_effort="medium",clean_development_cracks=reg["fixture"])


def verify(mode,r):
    root=ROOT/mode
    data=read(root/"measurement.json")
    log=root/"private/robot/flight.jsonl"
    events=lines(log)
    if (not data["complete"] or data["mode"]!=mode or data["sends"]!=0
            or list(root.rglob("sends.jsonl")) or list(root.rglob("model_calls.jsonl"))):
        raise ValueError("Unsettled calibration")
    begin=data["begin"]
    previous=[e["key"] for e in events if e["event"]=="move_end" and e["t"]<begin]
    now=[e["key"] for e in events if e["event"]=="move_end" and e["t"]>=begin]
    frames=[e for e in events if e["event"]=="camera_end"]
    if (previous!=r["path"] or not now or now[-1]!=r["destination"]
            or [v for v in now if not v.startswith("via-")]!=
               ([r["site"]] if mode=="repeat" else [])+[r["destination"]]
            or (mode=="repeat" and (len(frames)!=1 or frames[0]["key"]!=r["site"]
                  or frames[0]["name"]!=data["photo"] or frames[0]["t"]>data["ready"]))
            or mode=="hold" and frames or data["released"]<data["due"]
            or abs(data["due"]-begin-r["timer"])>.001):
        raise ValueError("Different path, timer or exposure")
    return dict(path=now,elapsed_s=data["end"]-begin,after_receipt_s=data["end"]-data["released"],
                retake_cost_s=data["ready"]-begin if frames else None,dispatches=0,
                files={str(p.relative_to(root)):digest(p) for p in [log,root/"measurement.json",root/"result.json"]})


def main():
    from scripts.flexed_v8_cpu import check
    parser=ArgumentParser()
    parser.add_argument("op",choices=["register","measure","verify","worker"])
    parser.add_argument("--arm",choices=["hold","repeat"])
    args=parser.parse_args()
    check()
    reg=design()
    manifest=ROOT/"registration.json"
    if args.op=="worker":
        if reg!=read(manifest) or not args.arm or (ROOT/args.arm).exists():
            raise ValueError("Incorrect or used measurement")
        one(args.arm,reg)
        return
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.op=="register":
            ROOT.mkdir(exist_ok=False)
            write(manifest,reg)
            print(reg["step"],reg["origin"],reg["site"],reg["destination"],reg["timer"])
            return
        if reg!=read(manifest):
            raise ValueError("Manifest changed")
        rows={}
        for key in reg["order"]:
            if not (ROOT/key).exists() and args.op=="measure":
                subprocess.run([sys.executable,"-m","scripts.flexed_v8_retake_motion","worker","--arm",key],
                               check=True,timeout=370)
            rows[key]=verify(key,reg)
            print(key,rows[key]["path"],rows[key]["elapsed_s"],flush=True)
        saved=rows["repeat"]["elapsed_s"]-rows["hold"]["elapsed_s"]
        penalty=rows["repeat"]["retake_cost_s"]
        out=dict(arms=rows,saved_to_next_s=saved,observed_retake_s=penalty,
                 break_even_if_same_cost=penalty/(penalty+saved) if saved>0 else None,
                 limit="Break-even assumes the only alternative is a requested retake at this same cost. "
                      "No rate estimate or new task time.")
        final=ROOT/"summary.json"
        if not final.exists() and args.op=="measure":
            write(final,out)
        if read(final)!=out:
            raise ValueError("Result changed")
        print(saved,penalty,out["break_even_if_same_cost"])


if __name__=="__main__":
    main()
