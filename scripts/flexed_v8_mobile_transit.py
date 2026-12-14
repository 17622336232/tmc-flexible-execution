"""An unscored motion-clock test of the first part of a shared action.

This is a replay of a timer and publicly named poses only. It creates no
inspection verdict, no artificial model response and no inference request.
"""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from time import monotonic,sleep

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE

CONDITIONS=("advance","wait","restore")
ROOT=BASE/"row-move-prefix-01"


def reference():
    ep=BASE/"row-dev10/without-history"
    src=ep/"private/robot/model_calls.jsonl"
    if digest(src)!=read(ep/"digests.json")["private/robot/model_calls.jsonl"]:
        raise ValueError("Changed reference")
    clocks=[r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"] for r in lines(src)
             if r["input"]["geometry"]["station"]=="D6"]
    if len(clocks)!=1 or not 0<clocks[0]<45:
        raise ValueError("Reference interval not unique")
    reg=read(ep.parent/"registration.json")
    files=[Path(__file__),Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_cpu.sh"),
           Path("research/flexed_v8/arrival.py"),src]
    return dict(clock_s=clocks[0],world=reg["world"],conditions=list(CONDITIONS),sends=0,
                settings=reg["settings"],files={str(p):digest(p) for p in files},
                phase=["S1","S2","S3","S4","S5","S6","D6"],target="D1",
                scope="Position and action timing only. No changes to an online trajectory.")


def test_motion(ep,condition,reg):
    from scripts.flexed_v8_cpu import command,pose
    from scripts.flexed_v8_row import Flight,flat
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate
    from research.flexed_v8.arrival import first_observed
    def measure(backend,ignored,robot,event,timeout):
        if geometry_hash(ep)!=reg["world"]:
            raise ValueError("Different calibration world")
        t=monotonic()
        flight=Flight(backend,robot,6,t+timeout)
        result=dict(condition=condition,sends=0,measured=False)
        try:
            # Public pose calibration. No camera files or semantic claims.
            for key in reg["phase"]:
                flight.move(key)
            target=reg["target"]
            origin=flight.active
            start=monotonic()
            release=start+reg["clock_s"]
            result.update(start=start,timer_due=release)
            if condition!="wait":
                candidate=first_observed(flat(pose(backend)),flight.goals[target],
                                         flight.visited,backend.check_goal)
                if candidate is None:
                    raise ValueError("No intermediate action required")
                key,point=candidate
                result.update(waypoint=key,begin=monotonic())
                if result["begin"]>=release:
                    raise RuntimeError("Timer already elapsed")
                flight.move(key,single=True,waypoint=point)
                result.update(arrived=monotonic())
            sleep(max(0.,release-monotonic()))
            result.update(resume=monotonic())
            flight.move(origin if condition=="restore" else target)
            reached=monotonic()
            result.update(reached=reached,window=reached-start,at=flight.active)
            flight.move("H")
            result.update(measured=True,home=monotonic(),motion_s=flight.motion)
        except Exception as e:
            result.update(error=type(e).__name__,reason=str(e)[:180])
        write(ep/"measurement.json",result)
        return dict(outcome="incomplete",records=[],summary="Motion timer only"),dict(
                   calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-t)
    simulate(command(ep,reg["settings"],180),agent_runner=measure,archive_external_rgb=False,
             clean_robot_effort="camera-only")


def summarize(reg):
    summary={}
    for key in CONDITIONS:
        ep=ROOT/key
        r=read(ep/"measurement.json")
        f=ep/"private/robot/flight.jsonl"
        events=lines(f)
        if r["sends"] or (ep/"private/robot/sends.jsonl").exists() or any(
                v["event"]=="camera_start" for v in events):
            raise ValueError("Unexpected acquisition or call")
        if not r["measured"]:
            raise ValueError("Do not credit failed motion")
        moves=[v for v in events if v["event"]=="move_start" and r["start"]<=v["t"]<=r["reached"]]
        if not moves or abs(r["timer_due"]-r["start"]-reg["clock_s"])>.00001:
            raise ValueError("Wrong timing interval")
        if (moves[0]["t"]<r["timer_due"])!=(key!="wait"):
            raise ValueError("Not the declared intervention")
        if any(v["t"]<r["timer_due"] for v in moves[1:]):
            raise ValueError("More than one anticipatory action")
        summary[key]=dict(moves=[v["key"] for v in moves],window=r["window"],
            departure=moves[0]["t"]-r["start"],end=r["at"],hash=digest(f),artifact=digest(ep/"measurement.json"))
    a,b,c=[summary[key] for key in CONDITIONS]
    if a["moves"]!=b["moves"] or a["end"]!=b["end"] or c["end"]!=reg["phase"][-1]:
        raise ValueError("Unmatched route or unverified return")
    gain=b["window"]-a["window"]
    lost=c["window"]-reg["clock_s"]
    data=dict(raw=summary,forward_saved_s=gain,reversal_cost_s=lost,
              reversal_fraction_limit=max(0.,gain)/(max(0.,gain)+lost),
              dispatches=0,registration=digest(ROOT/"registration.json"))
    write(ROOT/"summary.json",data)
    print("Forward, reversal, break-even",gain,lost,data["reversal_fraction_limit"])


def main():
    from scripts.flexed_v8_cpu import check
    check()
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("register",)+CONDITIONS+("summary",))
    mode=parser.parse_args().mode
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg=reference()
        path=ROOT/"registration.json"
        if mode=="register":
            ROOT.mkdir(exist_ok=False)
            write(path,reg)
            print(digest(path),reg["clock_s"],reg["conditions"])
            return
        if read(path)!=reg:
            raise ValueError("Registered sources changed")
        if mode=="summary":
            summarize(reg)
            return
        ep=ROOT/mode
        if ep.exists() or any(not (ROOT/k/"measurement.json").is_file() for k in CONDITIONS[:CONDITIONS.index(mode)]):
            raise RuntimeError("Never repeat a started position or skip a position")
        test_motion(ep,mode,reg)
        print(read(ep/"measurement.json"))


if __name__=="__main__":
    main()
