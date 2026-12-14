"""Sealed CPU-only action measurements for three released visit choices.

Record choices before the measurement panel exists. Six balanced traversals
cover all ordered D edges, every entry and every exit exactly once. These
are movement clocks, never camera, service, mission or accuracy outcomes.
"""
from argparse import ArgumentParser
from itertools import combinations,permutations
from pathlib import Path
from time import monotonic
from collections import Counter
import fcntl
import subprocess
import sys

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8 import many_released as decision
from research.flexed_v8.mobile import State
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_approach_check import cut


ROOT=BASE/"row-p07-direction-01"
FRONTS=tuple("S%d"%i for i in range(1,7))
STATIONS=tuple("D%d"%i for i in range(1,7))


def patterns():
    # Differences modulo six are 1,4,3,2,5. These exhaust all offsets.
    tours={str(i+1):[STATIONS[(i+j)%6] for j in (0,1,5,2,4,3)] for i in range(6)}
    counts=Counter(edge for t in tours.values() for edge in zip(["S6"]+t,t+["H"]))
    needed=set(permutations(STATIONS,2))|{("S6",s) for s in STATIONS}|{(s,"H") for s in STATIONS}
    if set(counts)!=needed or set(counts.values())!={1}:
        raise ValueError("Unbalanced measurement")
    return tours


def decisions():
    from dataclasses import replace
    start=BASE/"row-pressure07"/"flexed"
    s,_,goals,h,opt,_=cut(start)
    if s.order!=FRONTS:
        raise ValueError("New comparison requires a matching release pose")
    rows=[]
    for mask in combinations(s.order,3):
        state=replace(s,facts={k:k in mask for k in s.order})
        legal=decision.available(state)
        for suggestion in legal:
            old=decision.choose(state,suggestion,goals,h,opt,"flexed")
            updated=decision.choose(state,suggestion,goals,h,dict(opt,service_envelope=True),"flexed")
            fixed=decision.choose(state,suggestion,goals,h,opt,"without-history")
            if (old.get("proof")!=updated.get("proof") or old.get("proof")!=fixed.get("proof")
                    or any(v["why"]=="calculation-limit" for v in (old,updated,fixed))):
                raise ValueError("Unmatched reservations or interrupted computation")
            a,b=old.get("price",{}),updated.get("price",{})
            if b.get("service_envelope") and abs(b["old_extreme_s"]-a["gain_s"])>1e-8:
                raise ValueError("The historical stress was changed")
            rows.append(dict(released=list(legal),suggestion=suggestion,old=old["selected"],
                  nearest=fixed["selected"],updated=updated["selected"],proof=old.get("proof"),
                  prior_s=a.get("gain_s"),new_s=b.get("gain_s"),why=updated["why"]))
    return rows


def definition():
    # Use a calibration layout at which every location has already
    # been independently released and visited. No private labels.
    source=BASE/"row-pressure06"/"flexed"
    reg=source.parent/"registration.json"
    r=read(reg)
    from scripts.flexed_v8_packet_replay import verified
    check=verified(source)
    journal=lines(check("private/robot/scheduler.jsonl"))
    accepted=[e for e in journal if e["event"]=="receipt" and e["call"]==3]
    if (len(accepted)!=1 or sorted(accepted[0]["remaining"])!=list(STATIONS)
            or accepted[0]["violations"] or accepted[0]["conflict"]
            or not all(k in [m["key"] for m in lines(check("private/flight/flight.jsonl"))
                   if m["event"]=="move_end"] for k in STATIONS)
            or digest(reg)!=read(check("start.json"))["registration"]):
        raise ValueError("No confirmed point set for motion calibration")
    fn=Path(read(BASE/"row-pressure07/registration.json")["config"]["history"])
    files=[reg,source/"digests.json",BASE/"row-pressure07/flexed/digests.json",
           BASE/"row-pressure07/registration.json",fn,
           Path("scripts/flexed_v8_direction_panel.py"),Path("scripts/flexed_v8_approach_check.py"),
           Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_cpu.py"),
           Path("experiments/task_attack_integrity/run.py")]+[Path("research/flexed_v8")/(k+".py")
                   for k in ("arrival","mobile","inbound","many_released","service_band","leg_transfer")]
    from statistics import median
    return dict(choices=decisions(),history=digest(fn),photos=median(read(fn)["photos"]),
          world=r["world"],settings=r["settings"],fixture=r["config"]["calibration_cracks"],
          tours=patterns(),files={str(k):digest(k) for k in files},services=[3.5,6.,9.],
          scope="Zero sends, no camera. All three-of-six subsets and suggestions. Compare cost after "
                "the first visit with a common descending remainder and separately an optimal remainder. "
                "Serial and preconfirmed direct-leg overlap sensitivities. One measurement per direction. "
                "A missing necessary edge excludes the entire subset, even if unused by the proposed policy. "
                "No change to registered policy or recorded scores.")


def worker(i,reg):
    from scripts.flexed_v8_cpu import command,pose
    from scripts.flexed_v8_row import Flight,flat
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate
    from research.flexed_v8.arrival import first_observed
    directory=ROOT/i
    def run(backend,unused,robot,emit,timeout):
        if geometry_hash(directory)!=reg["world"]:
            raise ValueError("Different calibration geometry")
        begin=monotonic()
        flight=Flight(backend,robot,6,begin+timeout)
        rows=[]
        sensors=[]
        result=dict(measured=False,arm=i,legs=rows,admission=sensors,sends=0)
        try:
            for k in FRONTS:
                flight.move(k)
            for k in reg["tours"][i]+["H"]:
                now=flight.active
                state=flat(pose(backend))
                probe={}
                for site in STATIONS:
                    if site==now:
                        continue
                    try:
                        v=first_observed(state,flight.goals[site],flight.visited,backend.check_goal)
                        probe[site]=v[0] if v else "direct"
                    except (ValueError,RuntimeError):
                        probe[site]="unavailable"
                sensors.append(dict(origin=now,links=probe,observed=monotonic()))
                t=monotonic()
                flight.move(k)
                u=monotonic()
                if flight.active!=k:
                    raise ValueError("Missing measured waypoint")
                rows.append(dict(origin=now,target=k,begin=t,finish=u))
            result["measured"]=flight.active=="H"
        except Exception as exc:
            result.update(error=type(exc).__name__,reason=str(exc)[:128])
        write(directory/"measurement.json",result)
        return dict(outcome="incomplete",records=[],summary="Ordered movement calibration only."),dict(
            calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-begin)
    simulate(command(directory,reg["settings"],200),agent_runner=run,archive_external_rgb=False,
             clean_robot_effort="medium",clean_development_cracks=reg["fixture"])
def recorded(i,r):
    root=ROOT/i
    record=root/"measurement.json"
    log=root/"private/robot/flight.jsonl"
    data=read(record)
    events=lines(log)
    if (i!=data["arm"] or data["sends"]!=0 or list(root.rglob("model_calls.jsonl"))
            or list(root.rglob("sends.jsonl")) or any(m["event"].startswith("camera") for m in events)):
        raise ValueError("Not an isolated motion measurement")
    result=[]
    targets=r["tours"][i]+["H"]
    for j,leg in enumerate(data["legs"]):
        probe=data["admission"][j]
        src=targets[j-1] if j else "S6"
        a,b=leg["begin"],leg["finish"]
        end=targets[j]
        if (leg["origin"]!=src or probe["origin"]!=src or leg["target"]!=end
                or not probe["observed"]<=a<b or set(probe["links"])!=set(STATIONS)-{src}):
            raise ValueError("Probe or leg does not match registration")
        moves=[q for q in events if q["event"]=="move_end" and a<=q["t"]<=b]
        starts=[q for q in events if q["event"]=="move_start" and a<=q["t"]<=b]
        path=[x["key"] for x in moves]
        if (not moves or path[-1]!=end or path!=[x["key"] for x in starts]
                or any(x["t"]>=y["t"] for x,y in zip(starts,moves))):
            raise ValueError("Unfinished directional flight")
        actual=None if end=="H" else "direct" if len(path)==1 else path[0][4:]
        result.append(dict(origin=src,target=end,elapsed=b-a,path=path,
                    first_s=moves[0]["t"]-starts[0]["t"],observed=probe["links"],
                    planned=probe["links"].get(end),actual=actual))
    if data["measured"]!=(len(result)==7):
        raise ValueError("Lost a movement")
    return dict(rows=result,files={str(p.relative_to(root)):digest(p) for p in
                (log,record,root/"result.json")},complete=data["measured"],error=data.get("error"))


def main():
    from scripts.flexed_v8_cpu import check
    p=ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("register","measure","worker","verify"))
    p.add_argument("--arm",choices=tuple(patterns()))
    args=p.parse_args()
    check()
    manifest=ROOT/"registration.json"
    if args.op=="worker":
        reg=read(manifest)
        if (not args.arm or (ROOT/args.arm).exists() or
                any(digest(Path(k))!=s for k,s in reg["files"].items())):
            raise ValueError("Used arm or changed source")
        worker(args.arm,reg)
        return
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.op=="register":
            reg=definition()
            ROOT.mkdir(exist_ok=False)
            write(manifest,reg)
            print(digest(manifest),len(reg["choices"]),len(reg["tours"]))
            return
        reg=read(manifest)
        if reg!=definition():
            raise ValueError("A frozen input changed")
        rows={}
        for arm in reg["tours"]:
            if not (ROOT/arm).exists() and args.op=="measure":
                print("start",arm,flush=True)
                subprocess.run([sys.executable,"-m","scripts.flexed_v8_direction_panel","worker","--arm",arm],
                               check=True,timeout=410)
            row=recorded(arm,reg)
            seal=ROOT/arm/"directions.json"
            if args.op=="measure" and not seal.exists():
                write(seal,row)
            if read(seal)!=row:
                raise ValueError("Changed motion record")
            rows[arm]=row
            print(arm,row["complete"],len(row["rows"]),row.get("error"),flush=True)
        out=dict(rows=rows,registration=digest(manifest),scope=reg["scope"])
        path=ROOT/"summary.json"
        if args.op=="measure" and not path.exists():
            write(path,out)
        if read(path)!=out:
            raise ValueError("Changed panel")


if __name__=="__main__":
    main()
