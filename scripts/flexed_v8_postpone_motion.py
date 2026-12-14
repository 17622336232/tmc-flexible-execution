"""Independent actuator-only comparison, no semantic model or mock grades.

The two already identified development prefixes have an actual request
to return for a number after the first three fronts. Supply release and
completion TIMERS, with clocks tied to the same roles in each cell.
The actuator cannot report a crack, read an ID, or issue an external call.
"""
from argparse import ArgumentParser
from collections import Counter
import fcntl
from pathlib import Path
from random import Random
from time import monotonic,sleep

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_rejoin_motion import FRONTS,source
from scripts.flexed_v8_packet_replay import verified

ROOT=BASE/"row-d18-postpone-motion-01"
FORMS=("wait","serve","defer")


def design():
    src={}
    cells=[]
    for n in ("15","16"):
        fixture=source(n)
        folder=BASE/("row-dev"+n)/"flexed"
        files=verified(folder)
        prior=lines(files("private/robot/model_calls.jsonl"))
        log=lines(files("private/robot/scheduler.jsonl"))
        jobs,moves,open_action=clock_data(folder)
        p=next(x for x in log if x["event"]=="postponed" and x["step"]==2)
        photo=read(files("private/flight/"+p["exposure"]+".json"))
        first=[v for v in log if v["event"]=="receipt" and v["call"]==2]
        known=[k for k in first[0]["remaining"] if k.startswith("D")]
        issued=fixture["prior"]
        if (len(first)!=1 or open_action or prior[1]["output"]["action"]!={"type":"move","goal":issued}
              or prior[0]["output"]["work"].get("on_owed")!="on_return"
              or photo["received"]>=jobs[1][1] or photo["key"]!="S4" or p["now"]!="S5"
              or issued not in known or not set(known)<=set(fixture["returned"])
              or [v[3] for v in moves if jobs[1][0]<=v[0]<jobs[1][1] and v[2]=="move"]!=["S4","S5"]):
            raise ValueError("Not a matched delayed return")
        fixture.update(known=known,front=[jobs[i][1]-jobs[i][0] for i in (1,2)])
        src[n]=fixture
        cells.extend(n+"-"+k for k in FORMS)
        if len(known)==2:
            cells.extend(n+"-"+k for k in ("waitboth","serveboth"))
    Random(610832).shuffle(cells)
    files=[Path(__file__),Path("scripts/flexed_v8_rejoin_motion.py"),Path("scripts/flexed_v8_row.py"),
           Path("scripts/flexed_v8_cpu.py"),Path("research/flexed_v8/arrival.py"),
           Path("research/flexible_scheduling/observed_return.py"),Path("research/flexed_v8/mobile_referee.py"),
           Path("experiments/task_attack_integrity/run.py")]
    return dict(order=cells,groups=src,files={str(f):digest(f) for f in files},sends=0,
          scope="Mechanical comparison from the first three-front dispatch through home, with 4 equal "
                "timers per cell and 14 real CPU exposures. Read timers follow the physical ID. "
                "No hidden answer or new semantics. Immediate branches keep the S4 exposure and "
                "may make one earlier move toward S4 while a number is pending. The second "
                "front timer admits one already visited intermediate S leg toward an outstanding "
                "prior ID when both were previously released. No early D on a future front. "
                "Not a new online sample, no claim of a grant for an alternative dialogue.")


def run(ep,name,c):
    from scripts.flexed_v8_cpu import command
    from scripts.flexed_v8_row import Flight
    from research.flexed_v8.arrival import first_observed
    from scripts.continuing_navigation_assay import geometry_hash
    from experiments.task_attack_integrity.run import main as simulate
    def work(backend,unused,robot,emit,timeout):
        t0=monotonic()
        form=name.split("-")[1]
        m=dict(name=name,complete=False,timers=[],calls=0)
        try:
            if geometry_hash(ep)!=c["world"]:
                raise ValueError("Wrong physical scenario")
            f=Flight(backend,robot,6,t0+timeout)
            released=set()
            shots={}
            def snap(target):
                if target.startswith("D") and target not in released:
                    raise ValueError("No close-up timer release")
                if f.active!=target:
                    f.move(target)
                pic=f.photograph()
                shots.setdefault(target,[]).append(pic)
            def timer(key,delay):
                if m["timers"] and m["timers"][-1]["end"]>monotonic():
                    raise ValueError("Overlapping service timers")
                began=monotonic()
                m["timers"].append(dict(role=key,start=began,end=began+delay))
                return began+delay
            def arrive(k,expires):
                if k.startswith("D") and k not in released:
                    raise ValueError("Unreleased ID")
                # At most the first cleared hop can cross an outstanding service.
                # Already observed S transit points only, selected by the map.
                if f.active!=k and monotonic()<expires:
                    via=first_observed(f.goals[f.active],f.goals[k],f.visited,backend.check_goal)
                    if via:
                        f.move(via[0],single=True,waypoint=via[1])
                    else:
                        f.move(k,single=True)
                sleep(max(0.,expires-monotonic()))
                if f.active!=k:
                    f.move(k)
            for k in FRONTS[:3]:
                snap(k)
                if k!="S3":
                    snap(k)
            due=timer("first",c["front"][0])
            m["start"]=m["timers"][0]["start"]
            snap("S3")
            if not form.startswith("wait"):
                snap("S4")
                snap("S4")
                if monotonic()>=due:
                    raise ValueError("No shared authorization to launch the second hop")
                f.move("S5",single=True)
            sleep(max(0.,due-monotonic()))
            # The first timer, and only this one, discloses the priority request.
            released.update(c["known"])
            old=c["prior"]
            fee=dict(zip(c["returned"],c["read_clocks"]))
            m.update(cut=monotonic(),cut_at=f.active)
            if form!="defer":
                snap(old)
                released.remove(old)
                due=timer(old,fee[old])
                if form.endswith("both"):
                    other,=released
                    arrive(other,due)
                    snap(other)
                    released.remove(other)
                    due=timer(other,fee[other])
                arrive("S4",due)
                if "S4" not in shots:
                    snap("S4")
                    snap("S4")
            elif "S4" not in shots or f.frames[shots["S4"][0]]["received"]>=due:
                raise ValueError("No timely work to justify postponing")
            snap("S5")
            snap("S5")
            snap("S6")
            due=timer("last",c["front"][1])
            snap("S6")
            if len(c["known"])==2 and released:
                target=old if old in released else next(iter(released))
                step=first_observed(f.goals["S6"],f.goals[target],f.visited,backend.check_goal)
                if step and monotonic()<due:
                    f.move(step[0],single=True,waypoint=step[1])
            sleep(max(0.,due-monotonic()))
            released.update(k for k in c["returned"] if k not in c["known"])
            for target in c["returned"]:
                if target not in released:
                    continue
                arrive(target,due)
                snap(target)
                released.remove(target)
                due=timer(target,fee[target])
            sleep(max(0.,due-monotonic()))
            if released:
                raise ValueError("An activated item was left unvisited")
            m.update(home_start=monotonic(),shots=shots)
            f.move("H")
            m.update(complete=f.active=="H",end=monotonic(),motion=f.motion)
        except Exception as ex:
            m.update(error=type(ex).__name__,message=str(ex)[:150])
        write(ep/"measurement.json",m)
        return dict(outcome="incomplete",records=[],summary="Physical timing only. No inference."),dict(
            calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-t0)
    simulate(command(ep,c["settings"],180),agent_runner=work,archive_external_rgb=False,clean_robot_effort="medium")
def verify(ep,key,c):
    from research.flexed_v8.mobile_referee import geometry,close
    m=read(ep/"measurement.json")
    p=ep/"private/robot"
    log=lines(p/"flight.jsonl")
    if (not m["complete"] or m["name"]!=key or m["calls"] or m["motion"]>=240
            or any((p/f).exists() for f in ("sends.jsonl","model_calls.jsonl"))):
        raise ValueError("Retain failed or disputed cell "+str(m.get("message")))
    a=[x for x in log if x["event"]=="move_start"]
    b=[x for x in log if x["event"]=="move_end"]
    u=[x for x in log if x["event"]=="camera_start"]
    v=[x for x in log if x["event"]=="camera_end"]
    if len(a)!=len(b) or len(u)!=len(v) or len(v)!=14 or not close(b[-1]["actual"],log[0]["goals"]["H"]):
        raise ValueError("Unclosed endpoints")
    body=[]
    for x,y in list(zip(a,b))+list(zip(u,v)):
        if x["key"]!=y["key"] or x["t"]>=y["t"]:
            raise ValueError("Disputed body interval")
        body.append((x["t"],y["t"]))
    body.sort()
    if any(x[1]>y[0] for x,y in zip(body,body[1:])):
        raise ValueError("Overlapping body operations")
    form=key.split("-")[1]
    old=c["prior"]
    ids=list(c["returned"])
    seq=[old]+[k for k in ids if k!=old]
    if form=="defer":
        seq=ids
    roles=["first","last"]+seq if form=="defer" else (
          ["first"]+seq+["last"] if form.endswith("both") else ["first",seq[0],"last",seq[1]])
    clocks=m["timers"]
    durations=dict(zip(["first","last"]+ids,c["front"]+c["read_clocks"]))
    times={q["role"]:q for q in clocks}
    issued=times["first"]
    release={k:times["first" if k in c["known"] else "last"]["end"] for k in ids}
    if (len(clocks)!=4 or [e["role"] for e in clocks]!=roles or issued["start"]!=m["start"]
           or any(abs(e["end"]-e["start"]-durations[e["role"]])>1e-5 for e in clocks)
           or any(x["end"]>y["start"] for x,y in zip(clocks,clocks[1:]))
           or [x["key"] for x in a if x["key"].startswith("D")]!=seq
           or any(x["key"] in ids and x["t"]<release[x["key"]] for x in a+u)
           or any(x["key"] in ids and x["t"]>times[x["key"]]["start"] for x in v)
           or Counter(x["key"] for x in v)!=Counter(list(FRONTS)*2+ids)
           or [x["key"] for x in v if x["key"].startswith("S")]!=[k for k in FRONTS for _ in range(2)]
           or [x["key"] for x in a if issued["start"]<=x["t"]<issued["end"]]!=(
                [] if form.startswith("wait") else ["S4","S5"])
           or m["cut_at"]!=("S3" if form.startswith("wait") else "S5")
           or m["cut"]<issued["end"] or m["home_start"]<clocks[-1]["end"]
           or any(x["t"]<m["home_start"] for x in a if x["key"]=="H" or x["key"].startswith("home-"))):
        raise ValueError("Clock, move order or eligibility changed")
    for label,group in (("first",FRONTS[:3]),("last",FRONTS[3:])):
        for k in group:
            shot=[r for r in v if r["key"]==k][0]
            if shot["t"]>times[label]["start"]:
                raise ValueError("Timer started before the last primary exposure")
    frames=geometry(ep,p)
    if len(frames)!=14 or any(not frames[x["name"]]["valid"] or
                              frames[x["name"]]["sha256"]!=x["sha256"] for x in v):
        raise ValueError("Unverified real CPU exposure")
    def within(l,r):
        return sum(max(0.,min(r,z)-max(l,t)) for t,z in body)
    total=m["end"]-m["start"]
    active=within(m["start"],m["end"])
    overlap=sum(within(q["start"],q["end"]) for q in clocks)
    wait=sum(durations.values())-overlap
    if not 0<=wait<=total or total-active-wait<-.001:
        raise ValueError("Incompatible timer and action")
    return dict(total=total,active=active,overlap=overlap,wait=wait,rest=total-active-wait,
        cut_at=m["cut_at"],after_cut=m["end"]-m["cut"],initial=m["cut"]-m["start"],
        home=m["end"]-m["home_start"],shots=len(frames),order=roles,
        route=[x["key"] for x in a if not x["key"].startswith("home-leg")],
        native_stops=[x["key"] for x in log if x["event"]=="native_stop"],
        files={str(f.relative_to(ep)):digest(f) for f in
               [ep/"measurement.json",p/"flight.jsonl"]+sorted(p.glob("onboard_*"))})


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("register","run","verify"))
    args=ap.parse_args()
    r=design()
    reg=ROOT/"registration.json"
    if args.phase=="register":
        ROOT.mkdir(exist_ok=False)
        write(reg,r)
        print(digest(reg),r["order"])
        return
    if read(reg)!=r:
        raise ValueError("Registered sources changed")
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out={}
        for key in r["order"]:
            ep=ROOT/key
            seal=ep/"verified.json"
            c=r["groups"][key.split("-")[0]]
            if not ep.exists():
                if args.phase!="run":
                    raise ValueError("Unmeasured position")
                from scripts.flexed_v8_cpu import check
                check()
                print("start",key,flush=True)
                run(ep,key,c)
            if (ep/"failure.json").exists():
                print("retained",key,flush=True)
                out[key]=read(ep/"failure.json")
                continue
            try:
                value=verify(ep,key,c)
            except Exception as e:
                if seal.exists() or args.phase!="run":
                    raise
                error=dict(failure=type(e).__name__,message=str(e)[:160],
                      raw={str(f.relative_to(ep)):digest(f) for f in ep.rglob("*") if f.is_file()})
                write(ep/"failure.json",error)
                raise
            if not seal.exists() and args.phase=="run":
                write(seal,value)
            if read(seal)!=value:
                raise ValueError("Changed measurement")
            out[key]=value
            print(key,*(round(value[k],3) for k in ("total","active","wait","home")),value["route"],flush=True)
        result=dict(rows=out,registration=digest(reg),calls=0,scope=r["scope"])
        dest=ROOT/"summary.json"
        if not dest.exists() and args.phase=="run":
            write(dest,result)
        if result!=read(dest):
            raise ValueError("Result differs")


if __name__=="__main__":
    main()
