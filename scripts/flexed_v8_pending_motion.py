"""Non-scored local motion comparison on a signed duplicate-advance case.

No model client is constructed. No images are interpreted. The measured
timer never influences a controller choice. The local simulator uses the
registered fixture, and only the motion rig sees the timed end condition.
"""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from time import monotonic,sleep

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_replay import verified
from scripts.flexed_v8_pending_coverage import scan
from scripts.flexed_v8_diagnostics import write

ARMS=("hold","repeat","omitted")
ROOT=BASE/"row-density-motion-01"


def design():
    ep=BASE/"row-pressure04"/"without-many-order"
    check=verified(ep)
    reg=ep.parent/"registration.json"
    data=read(reg)
    if (read(check("start.json"))["registration"]!=digest(reg)
            or data["config"]["study"]!="development"):
        raise ValueError("Changed development reference")
    _,cases=scan(ep)
    point,=[v for v in cases if v["target"].startswith("D")]
    k=point["target"]
    if (set(point["remaining_before"])!={point["at"],k}
            or not point["judged"] or not point["allowed"] or point["remaining"]
            or not point["complete"] or point["cited"]["source"] not in point["attached"]
            or point["cited"]["exposure"] not in point["previous_exposures"]):
        raise ValueError("Duplicate advance not proven in this completed log")
    seq=lines(check("private/robot/model_calls.jsonl"))
    last=seq[point["call"]-1]
    interval=last["return_monotonic_seconds"]-last["dispatched_monotonic_seconds"]
    events=lines(check("private/flight/flight.jsonl"))
    prefix=[e["key"] for e in events if e["event"]=="move_end"
            and e["t"]<=last["dispatched_monotonic_seconds"] and e["key"][0] in "SD"]
    if (prefix[-1]!=point["at"] or k not in prefix or len(seq)!=point["call"]
            or last["output"]["action"]!={"type":"move","goal":"H"} or not 0<interval<45):
        raise ValueError("Unmatched terminal receipt")
    files=[Path(__file__),Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_pending_coverage.py"),
           Path("research/flexed_v8/arrival.py"),Path("research/flexible_scheduling/observed_return.py"),
           reg,ep/"digests.json",Path("experiments/task_attack_integrity/run.py")]
    return dict(source={str(p):digest(p) for p in files},world=data["world"],settings=data["settings"],
          fixture=data["config"]["calibration_cracks"],prefix=prefix,site=k,timer=interval,
          order=list(ARMS),sends=0,scope="Unscored timing rig. Same meter and CPU world. "
             "Hold until return and go home vs repeat the final close-up before return. "
             "Omitted compares the extra time to have the replacement exposure ready, no hypothetical model latency.")


def one(root,mode,reg):
    from scripts.flexed_v8_row import Flight
    from scripts.flexed_v8_cpu import command
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate
    def run(backend,unused,robot,emit,timeout):
        if geometry_hash(root)!=reg["world"]:
            raise ValueError("Wrong development geometry")
        t=monotonic()
        result=dict(mode=mode,complete=False,sends=0)
        try:
            flight=Flight(backend,robot,6,t+timeout)
            # Measurement positions only. No attempt to recreate model inputs.
            for k in reg["prefix"]:
                flight.move(k)
            start=monotonic()
            due=start+reg["timer"]
            result.update(at=flight.active,start=start,deadline=due,travel_before=flight.motion)
            if mode!="repeat":
                sleep(max(0.,due-monotonic()))
            if mode!="hold":
                result["depart"]=monotonic()
                flight.move(reg["site"],single=True)
                result["photo"]=flight.photograph()
                result["ready"]=monotonic()
            sleep(max(0.,due-monotonic()))
            result["release"]=monotonic()
            flight.move("H")
            result.update(complete=flight.active=="H",end=monotonic(),motion=flight.motion)
        except Exception as exc:
            result.update(error=type(exc).__name__,reason=str(exc)[:120])
        write(root/"measurement.json",result)
        return dict(outcome="incomplete",records=[],summary="Motion timing only. No field decisions."),dict(
                calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-t)
    # Same isolated development fixture as the source; effort is a scene
    # eligibility setting. The custom runner above has no service interface.
    simulate(command(root,reg["settings"],180),agent_runner=run,archive_external_rgb=False,
             clean_robot_effort="medium",clean_development_cracks=reg["fixture"])


def series(reg,prepare=False):
    """Retain the first launch timeout, never restart an actual flight."""
    manifest=ROOT/"registration.json"
    original=read(manifest)
    if reg==original:
        return {k:k for k in ARMS}
    old="71bb1f7a6f93473de0b5ac1834fab6f897015b77c0d099e623fedccd2a9a9069"
    sources={**reg["source"],str(Path(__file__)):old}
    if original!={**reg,"source":sources}:
        raise ValueError("Changed source or fixture")
    failed=ROOT/"repeat"
    raw=failed/"private"
    logs=lines(raw/"events.jsonl")
    reason="ROS / RGB / LiDAR / external RGB not ready within startup timeout"
    if ((failed/"measurement.json").exists() or (raw/"robot").exists()
            or read(failed/"result.json").get("execution_completed") is not False
            or not logs or logs[0]["event"]!="episode_error" or logs[0]["message"]!=reason
            or any(r["event"] not in ("episode_error","episode_teardown_started","cleanup_error") for r in logs)
            or not read(ROOT/"hold/measurement.json")["complete"]):
        raise ValueError("Not the pre-flight initialization issue")
    f=ROOT/"isolation.json"
    fixes=dict(prior=digest(manifest),revised=reg,finished=digest(ROOT/"hold/measurement.json"),
        previous=digest(failed/"result.json"),failure=digest(raw/"events.jsonl"),
        correction="One isolated process per measurement. No resumed camera or task position.")
    if not f.exists() and prepare:
        if (ROOT/"repeat-isolated").exists() or (ROOT/"omitted").exists():
            raise ValueError("Unexpected start before registration")
        write(f,fixes)
    if read(f)!=fixes:
        raise ValueError("Changed launch accounting")
    return dict(hold="hold",repeat="repeat-isolated",omitted="omitted")


def summary(reg):
    paths=series(reg)
    rows={}
    for name in ARMS:
        p=ROOT/paths[name]
        rec=read(p/"measurement.json")
        d=p/"private/robot"
        f=d/"flight.jsonl"
        events=lines(f)
        if (not rec["complete"] or rec["mode"]!=name or rec["sends"] or any(
                (d/k).exists() for k in ("sends.jsonl","model_calls.jsonl"))):
            raise ValueError("Arm did not complete as a motion-only measurement")
        before=[x["key"] for x in events if x["event"]=="move_end" and x["t"]<=rec["start"]
                and x["key"][0] in "SD"]
        after=[x for x in events if x["event"]=="move_start" and x["t"]>=rec["start"]]
        shots=[x for x in events if x["event"]=="camera_end"]
        if (before!=reg["prefix"] or rec["at"]!=reg["prefix"][-1]
                or abs(rec["deadline"]-rec["start"]-reg["timer"])>.00001
                or [x["key"] for x in shots]!=([] if name=="hold" else [reg["site"]])
                or any(digest(d/(x["name"]+".jpg"))!=x["sha256"] for x in shots)
                or (after[0]["t"]<rec["deadline"])!=(name=="repeat")
                or [x["key"] for x in after if not x["key"].startswith("home-leg-")]
                   !=([] if name=="hold" else [reg["site"]])+["H"]
                or after[-1]["t"]<rec["deadline"]):
            raise ValueError("Motion arm violates registered schedule")
        rows[name]=dict(source=digest(f),seal=digest(p/"measurement.json"),time=rec["end"]-rec["start"],
            available=max(0.,rec.get("ready",rec["deadline"])-rec["deadline"]),
            motion=rec["motion"]-rec["travel_before"],home=rec["end"]-rec["release"],
            route=[x["key"] for x in after])
    benefit=rows["repeat"]["time"]-rows["hold"]["time"]
    loss=rows["omitted"]["available"]-rows["repeat"]["available"]
    return dict(rows=rows,gain_given_complete=benefit,cost_to_replace_if_missing=loss,
            break_even_usable=loss/(benefit+loss) if benefit>0 and loss>0 else None,
            registration=digest(ROOT/"registration.json"),calls=0,
            scope="A paired timer sensitivity. No estimate of the probability of a usable response. "
                  "Omission ends at replacement readiness. No second response, success or independent efficacy implied.")


def main():
    from scripts.flexed_v8_cpu import check
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","next","verify"))
    args=p.parse_args()
    check()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=design()
        path=ROOT/"registration.json"
        if args.mode=="register":
            ROOT.mkdir(exist_ok=False)
            write(path,r)
            print(digest(path),r["timer"],r["prefix"])
            return
        paths=series(r,prepare=args.mode=="next")
        for a in ARMS:
            ep=ROOT/paths[a]
            if ep.exists():
                if not (ep/"measurement.json").is_file() or not read(ep/"measurement.json")["complete"]:
                    raise ValueError("Retain incomplete intervention")
                continue
            if args.mode!="next":
                raise ValueError("Not complete")
            one(ep,a,r)
            if not (ep/"measurement.json").is_file():
                raise ValueError("Retain startup failure and simulator logs")
            result=read(ep/"measurement.json")
            print(result,flush=True)
            if not result["complete"]:
                raise ValueError("Retain incomplete observation")
            # The next ROS master requires a fresh adapter process.
            if a!=ARMS[-1]:
                return
        out=summary(r)
        if args.mode=="next":
            write(ROOT/"summary.json",out)
        elif read(ROOT/"summary.json")!=out:
            raise ValueError("Changed motion result")
        print(out)


if __name__=="__main__":
    main()
