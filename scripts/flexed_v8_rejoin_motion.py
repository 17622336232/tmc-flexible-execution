"""Unscored physical timing of strict front-to-detail continuations.

Only two pre-existing posts in the ordinary, completed triple history.
This is a timing rig, with synthetic timer signals. It cannot answer a
question, create a model receipt, grade task success or send any request.
Alternative early legs end at previously observed S poses only.
"""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from time import monotonic,sleep

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_replay import verified
from scripts.flexed_v8_diagnostics import write

ROOT=BASE/"row-permit-motion-01"
FRONTS=tuple("S%d"%i for i in range(1,7))
# Branch order fixed before the first new measurement. The unmodified
# fallback and direct continuation coincide given an unchanged instruction.
ORDER=("15-wait","16-across","15-back","16-short","15-short","16-wait","15-across")


def source(g):
    ep=BASE/("row-dev"+g)/"flexed"
    check=verified(ep)
    reg=ep.parent/"registration.json"
    r=read(reg)
    if (read(check("start.json"))["registration"]!=digest(reg) or r["config"]["study"]!="development"
            or r["config"]["count"]!=6 or r["config"].get("calibration_cracks") is not None):
        raise ValueError("Changed source trial")
    check("private/flight/flight.jsonl")
    jobs,body,end=clock_data(ep)
    runs=lines(check("private/robot/model_calls.jsonl"))
    events=lines(check("private/robot/scheduler.jsonl"))
    if len(runs)!=5 or len(jobs)!=5 or end or any(j.get("error") for j in runs):
        raise ValueError("Timing records incomplete")
    prev=runs[1]["output"]["action"]["goal"]
    released=set()
    for n,x in enumerate(runs[:3],1):
        accepted=next(e["accepted"] for e in events if e["event"]=="receipt" and e["call"]==n)
        from scripts.flexed_v8_packet_replay import exposures
        photos=exposures(check,x)
        for a in x["output"].get("records",[]):
            k=a["object_id"]
            if a["facts"].get("cracked") is True:
                if k not in accepted or photos[a["evidence_image_id"]]["key"]!=k:
                    raise ValueError("Not a source-bound front")
                released.add("D"+k[1:])
    targets=[x["output"]["action"]["goal"] for x in runs[2:4]]
    group=[t["station"] for t in runs[2]["input"]["pending_surveys"]]
    spare,=[v for v in events if v["event"]=="sweep-spare" and v["step"]==3 and v["site"]=="S6"]
    hold=jobs[2][1]-spare["t"]
    forward=[k for a,b,z,k in body if z=="move" and b<spare["t"]]
    if (tuple(forward)!=FRONTS or not 0<hold<45 or tuple(group)!=FRONTS[-3:]
            or not any(z["event"]=="postponed" and z["step"]==2 and z["site"]==prev for z in events)
            or len(released)!=2 or set(targets)!=released or prev not in released
            or runs[-1]["output"]["action"]["goal"]!="H" or
            (g=="16")!=(prev==targets[0])):
        raise ValueError("Different exposure or return conditions")
    return dict(world=r["world"],settings=r["settings"],registration=digest(reg),
                seal=digest(ep/"digests.json"),prior=prev,returned=targets,
                remaining=hold,read_clocks=[b-a for a,b,_,_ in jobs[3:]])


def design():
    code=[Path(__file__),Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_cpu.py"),
          Path("research/flexed_v8/arrival.py"),Path("research/flexible_scheduling/observed_return.py"),
          Path("experiments/task_attack_integrity/run.py"),Path("research/flexed_v8/mobile_referee.py")]
    return dict(groups={g:source(g) for g in ("15","16")},order=list(ORDER),
                charges=.04,sends=0,files={str(f):digest(f) for f in code},
                scope="CPU-only local camera timing. No semantic achievement or transmitted image. "
                "After the terminal spare, fixed measured residual wait, first D only after timer, "
                "first ID elapsed overlaps next pre-cleared hop, home only after both timers. "
                "Compare same conditional branch through all remaining physical actions.")


def one(ep,name,reg):
    from scripts.flexed_v8_row import Flight
    from scripts.flexed_v8_cpu import command
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate
    from research.flexed_v8.arrival import first_observed
    g,arm=name.split("-")
    c=reg["groups"][g]

    def run(backend,unused,robot,emit,timeout):
        t=monotonic()
        m=dict(name=name,complete=False,sends=0)
        try:
            if geometry_hash(ep)!=c["world"]:
                raise ValueError("Unmatched geometry")
            f=Flight(backend,robot,6,t+timeout)
            for k in FRONTS:
                f.move(k)
                f.photograph()
            f.photograph()
            start=monotonic()
            due=start+c["remaining"]
            m.update(start=start,due=due)
            if arm!="wait":
                sleep(reg["charges"])
                # Previously visited S only. No goal queried for an
                # unconfirmed number at this point.
                via="S5" if arm=="short" else "S4"
                f.move(via,single=True,waypoint=f.visited[via])
                m["intermediate"]=monotonic()
            sleep(max(0.,due-monotonic()))
            m["resume"]=monotonic()
            first,nxt=c["returned"]
            if arm=="back":
                f.move("S6")
            f.move(first)
            m["first_arrival"]=monotonic()
            f.photograph()
            m["first_ready"]=monotonic()
            new=m["first_ready"]+c["read_clocks"][0]
            step=first_observed(f.goals[first],f.goals[nxt],f.visited,backend.check_goal)
            if step:
                f.move(step[0],single=True,waypoint=step[1])
                sleep(max(0.,new-monotonic()))
                f.move(nxt)
                f.photograph()
            else:
                f.move(nxt,single=True)
                f.photograph()
                sleep(max(0.,new-monotonic()))
            m["second_ready"]=monotonic()
            sleep(c["read_clocks"][1])
            m["home_start"]=monotonic()
            f.move("H")
            m.update(complete=f.active=="H",end=monotonic(),motion=f.motion)
        except Exception as ex:
            m.update(error=type(ex).__name__,message=str(ex)[:160])
        write(ep/"measurement.json",m)
        return dict(outcome="incomplete",records=[],summary="Motion evidence only. No semantic requests."),dict(
            calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-t)

    simulate(command(ep,c["settings"],180),agent_runner=run,archive_external_rgb=False,
             clean_robot_effort="medium")


def verify(ep,c,name):
    from research.flexed_v8.mobile_referee import geometry,close
    p=ep/"private/robot"
    f=p/"flight.jsonl"
    m=read(ep/"measurement.json")
    e=lines(f)
    visits=[r for r in e if r["event"]=="move_start"]
    arrivals=[r for r in e if r["event"]=="move_end"]
    photos=[r for r in e if r["event"]=="camera_end"]
    pre=[r["key"] for r in visits if m["start"]<r["t"]<m["due"]]
    expected=[] if name.endswith("wait") else ["via-S5" if name.endswith("short") else "via-S4"]
    homes=[r for r in visits if r["key"]=="H" or r["key"].startswith("home-leg-")]
    if (not m["complete"] or m["name"]!=name or m["sends"] or
            any((p/path).exists() for path in ("sends.jsonl","model_calls.jsonl")) or
            [r["key"] for r in photos]!=list(FRONTS)+["S6"]+c["returned"] or
            [r["key"] for r in visits if r["key"].startswith("D")]!=c["returned"] or
            len(visits)!=len(arrivals) or pre!=expected or
            any(r["t"]<m["due"] for r in visits if r["key"].startswith("D")) or
            abs(m["due"]-m["start"]-c["remaining"])>1e-5 or
            not close(arrivals[-1]["actual"],e[0]["goals"]["H"]) or
            homes[0]["t"]<m["home_start"] or m["home_start"]-m["second_ready"]<c["read_clocks"][1]
            or m["second_ready"]-m["first_ready"]<c["read_clocks"][0]):
        raise ValueError("Changed timing contract")
    frames=geometry(ep,p)
    if (len(frames)!=len(photos) or any(not frames[x["name"]]["valid"] or
            frames[x["name"]]["sha256"]!=x["sha256"] for x in photos)):
        raise ValueError("Exposure verification failed")
    return dict(first=m["first_arrival"]-m["start"],photo=m["first_ready"]-m["start"],
        suffix=m["end"]-m["start"],after=m["end"]-m["first_ready"],valid=len(frames),
        motion=m["motion"],path=[v["key"] for v in visits[6:]],files={
            str(q.relative_to(ep)):digest(q) for q in [ep/"measurement.json",f]+sorted(p.glob("onboard_*"))})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","next","verify"))
    arg=p.parse_args()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=design()
        file=ROOT/"registration.json"
        if arg.mode=="register":
            ROOT.mkdir(exist_ok=False)
            write(file,r)
            print(digest(file),r["order"])
            return
        if read(file)!=r:
            raise ValueError("Development timing protocol changed")
        out={}
        for name in r["order"]:
            ep=ROOT/name
            g=r["groups"][name.split("-")[0]]
            if not ep.exists():
                if arg.mode!="next":
                    raise ValueError("Unfinished timetables")
                from scripts.flexed_v8_cpu import check
                check()
                one(ep,name,r)
                rec=verify(ep,g,name)
                write(ep/"verified.json",rec)
                print(name,{k:v for k,v in rec.items() if k!="files"},flush=True)
                return
            if not (ep/"verified.json").exists():
                raise ValueError("Retain incomplete flight")
            out[name]=read(ep/"verified.json")
            if arg.mode=="verify" and out[name]!=verify(ep,g,name):
                raise ValueError("Changed measurement")
        if arg.mode=="next":
            raise ValueError("No more arms")
        result=dict(rows=out,registration=digest(file),calls=0)
        summary=ROOT/"summary.json"
        if not summary.exists():
            write(summary,result)
        elif read(summary)!=result:
            raise ValueError("Result changed")
        for name,v in out.items():
            print(name,v["first"],v["suffix"],v["path"])


if __name__=="__main__":
    main()
