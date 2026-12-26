"""Pair terminal messages to actual CPU flight commands without regrading.

ROS stamps approximately locate a closure relative to the corresponding
planner goal. They cannot recover the client's receipt latency, the full
dwell trajectory, or the result of a hypothetical retry.
"""
from argparse import ArgumentParser
from math import dist
from pathlib import Path
from research.flexed_v8.history import digest
from research.flexed_v8.motion_feedback import CLOSED
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_joint_protocol import BASE
from scripts.flexed_v8_cohort_report import save_table


def events(log):
    rec=[]
    for text in log.read_text().splitlines():
        line=text.split(maxsplit=3)
        if len(line)!=4:
            continue
        stamp,level,node,raw=line
        message=raw.rpartition("] ")[-1]
        if node=="/vla_planner" and message.startswith("Received goal: "):
            goal=[float(s) for s in message.split(": ")[1].split(",")]
            if len(goal)!=3:
                raise ValueError("Invalid logged geometry")
            rec.append(dict(start=float(stamp),target=goal,closures=[],hover=[],warnings=0))
        elif node=="/vla_flight_controller" and message==CLOSED and level in ("WARN","ERROR"):
            if not rec:
                raise ValueError("No matching published goal")
            rec[-1]["closures"].append(float(stamp))
        elif node=="/vla_flight_controller" and message=="Flight: FLYING -> HOVERING" and rec:
            rec[-1]["hover"].append(float(stamp))
        elif node=="/vla_planner" and "LiDAR scan stale" in message and rec:
            rec[-1]["warnings"]+=1
    return rec


def measured(ep):
    p="private/flight/flight.jsonl"
    seal=read(ep/"digests.json")
    if digest(ep/p)!=seal[p] or digest(ep/"start.json")!=seal["start.json"]:
        raise ValueError("Changed physical trace")
    cfg=read(ep.parent/"registration.json")["config"]
    if read(ep/"start.json")["registration"]!=digest(ep.parent/"registration.json"):
        raise ValueError("Different mission")
    a=[r for r in lines(ep/p) if r["event"]=="move_start"]
    b=[r for r in lines(ep/p) if r["event"] in ("move_end","move_failure")]
    log,=[p for p in ep.glob("simulation/private/roslog/*/rosout.log") if not p.parent.is_symlink()]
    reported=events(log)
    if len(a)!=len(b) or len(a)!=len(reported):
        raise ValueError("Incomplete flight correspondence")
    def point(p):
        return [p[k] for k in "xyz"]
    row=dict(group=cfg["id"],method=ep.name,legs=len(a),closures=0,verified_stops=0,normal_legs=0,
             over=0,max_normal=0.,returning=False,home_s=0.,home_exceeded=False,errors=0,flags=[])
    for i,(start,finish,event) in enumerate(zip(a,b,reported)):
        key=start["key"]
        if (key!=finish["key"] or dist(point(start["goal"]),event["target"])>.00001
                or i and start["t"]<b[i-1]["t"]):
            raise ValueError("Unaligned goal")
        elapsed=finish["t"]-start["t"]
        failed=finish["event"]=="move_failure"
        home=key=="H" or key.startswith("home-leg-")
        row["errors"]+=int(failed)
        if home:
            row["home_s"]+=elapsed
            row["returning"]|=key=="H" and not failed
        else:
            row["normal_legs"]+=1
            row["max_normal"]=max(elapsed,row["max_normal"])
            row["over"]+=int(elapsed>cfg["policy"]["move_bound"])
        for stamp in event["closures"]:
            if stamp<event["start"]:
                raise ValueError("Stale association")
            lag=stamp-event["start"]
            err=dist(point(finish["actual"]),event["target"])
            at_origin=dist(point(finish["actual"]),point(start["origin"]))
            row["closures"]+=1
            row["flags"].append(dict(goal=key,lag_s=round(lag,6),duration_s=round(elapsed,6),
                              previous_hover=any(event["start"]<t<=stamp for t in event["hover"]),
                              end_to_goal_m=round(err,6),end_to_origin_m=round(at_origin,6),
                              leg_failed=failed,after_leg=lag>elapsed))
            row["verified_stops"]+=int(failed and lag<=elapsed and at_origin<.10 and err>.25)
    row["home_exceeded"]=row["home_s"]>cfg["policy"]["home_bound"]
    row["home_s"]=round(row["home_s"],6)
    row["max_normal"]=round(row["max_normal"],6)
    return row,digest(log)


def corpus():
    data=[]
    logs={}
    for root in sorted(BASE.glob("row-cross*/*/digests.json")):
        ep=root.parent
        if not (ep/"private/flight/flight.jsonl").is_file():
            continue
        n=int(ep.parent.name[9:])
        if not 1<=n<=80:
            continue
        row,sha=measured(ep)
        data.append(row)
        logs[str(ep.relative_to(BASE))]=sha
    if len(logs)!=304 or len(data)!=len(logs):
        raise ValueError("Unexpected historical cohort")
    return dict(rows=data,auxiliary_ros_digests=logs)


def report(data):
    for flag in ("earlier","last-development","all"):
        rows=[v for v in data["rows"] if flag=="all" or
              (int(v["group"][9:])<=73)==(flag=="earlier")]
        yield dict(period=flag,arms=len(rows),**{k:sum(v[k] for v in rows) for k in
                        ("legs","normal_legs","over","returning","home_exceeded","closures","verified_stops","errors")},
                   longest_s=max(v["max_normal"] for v in rows),max_home_s=max(v["home_s"] for v in rows))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--table",type=Path)
    args=parser.parse_args()
    snapshot=corpus()
    for r in snapshot["rows"]:
        if r["flags"]:
            print(r["group"],r["method"],r["flags"])
    table=list(report(snapshot))
    print(*table,sep="\n")
    if args.archive:
        if args.archive.exists():
            if read(args.archive)!=snapshot:
                raise ValueError("Unexpected prior snapshot")
        else:
            write(args.archive,snapshot)
    if args.table:
        save_table(args.table,table)
