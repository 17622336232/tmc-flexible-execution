"""Continue an unscored CPU measurement after a pre-flight sensor timeout.

Keep the first successful measurement and the failed boot separately.
Require exactly one fresh process for every remaining physical trial.
"""
from argparse import ArgumentParser
import fcntl
from pathlib import Path

from scripts.flexed_v8_deferred_motion import ROOT,registration,run,verify
from scripts.flexed_v8_mobile_analysis import BASE
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write


def initial():
    plan=ROOT/"registration.json"
    if read(plan)!=registration():
        raise ValueError("Original design changed")
    failure=ROOT/"wait"
    error=read(failure/"result.json").get("error") or {}
    events=lines(failure/"private/events.jsonl")
    if (error.get("message")!="ROS / RGB / LiDAR / external RGB not ready within startup timeout"
            or any(x.get("event") in ("sensors_ready","takeoff_requested","takeoff_complete")
                   for x in events) or (failure/"measurement.json").exists()
            or any(list(failure.rglob(k)) for k in ("flight.jsonl","sends.jsonl","model_calls.jsonl"))):
        raise ValueError("No retry of an existing physical or semantic result")
    return dict(base=digest(plan),script=digest(Path(__file__)),previous=digest(ROOT/"undo/checked.json"),
                failed=digest(failure/"result.json"),log=digest(failure/"private/events.jsonl"),
                order=["wait","advance"],slots=dict(wait="wait-isolated",advance="advance"),
                sends=0,reason="No takeoff, action, timer or model dispatch. Keep the preflight failure. "
                               "Isolate the two remaining intervals in separate processes.")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","next","verify"))
    action=parser.parse_args().mode
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=registration()
        status=initial()
        file=ROOT/"isolation.json"
        if action=="register":
            if any((ROOT/x).exists() for x in status["slots"].values()):
                raise ValueError("An isolated measurement exists")
            write(file,status)
            print(digest(file),status["order"])
            return
        if read(file)!=status:
            raise ValueError("Missing or changed recovery record")
        results={}
        for arm in r["order"]:
            ep=ROOT/status["slots"].get(arm,arm)
            new=not ep.exists()
            if new:
                if arm not in status["order"] or action!="next":
                    raise ValueError("Unmeasured")
                from scripts.flexed_v8_cpu import check
                check()
                print("Measuring",arm,flush=True)
                run(ep,arm,r)
            if not (ep/"measurement.json").is_file():
                raise ValueError("Keep incomplete measurement for inspection")
            q=verify(ep,arm,r)
            checkfile=ep/"checked.json"
            if new:
                write(checkfile,q)
                print(arm,q["duration"],q["frames"],q["path"],flush=True)
                return
            if read(checkfile)!=q:
                raise ValueError("Measurement changed")
            results[arm]=q
        if action!="verify":
            raise ValueError("No remaining position")
        metrics=dict(registration=status["base"],isolation=digest(file),rows=results,
                     gain_s=results["wait"]["duration"]-results["advance"]["duration"],
                     rollback_s=results["undo"]["after_reply"],sends=0,preflight_failure=status["failed"],
                     scope=r["scope"])
        out=ROOT/"summary.json"
        if not out.exists():
            write(out,metrics)
        if read(out)!=metrics:
            raise ValueError("Altered analysis")
        print("Difference",metrics["gain_s"],"rollback",metrics["rollback_s"])


if __name__=="__main__":
    main()
