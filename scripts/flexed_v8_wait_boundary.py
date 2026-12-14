"""What remains on the critical path once a transit has actually stopped?

The old controller releases only its first observed waypoint; this offline
calculation does not command a second flight. Include every ordinary transit
through the indicated cut, including failures and arrivals after a reply.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.transit import savings
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_replay import verified
from scripts.flexed_v8_diagnostics import write


def price(h,via,target,age,opt):
    # No current service duration is an argument. The historical lower
    # outbound and upper undo times are a directional stress diagnostic.
    table=h.get("release_routes",{}).get("6",{})
    to=table.get(via+">"+target)
    back=table.get(target+">"+via)
    if (not to or not back or min(to["groups"],back["groups"])<3
            or to.get("failed") or back.get("failed")):
        return dict(reason="insufficient-directional-data")
    return savings(h["two_released"],age,to["min"],back["max"],
                   opt["compute_ms"]/1000.,opt["min_rows"])


def observe(last):
    roles=[]
    transits=[]
    seals={}
    for n in range(1,last+1):
        group="row-dev%02d"%n
        trial=BASE/group
        frozen=read(trial/"registration.json")
        cfg=frozen["config"]
        if cfg["id"]!=group or cfg.get("calibration_cracks") is not None:
            raise ValueError("Only ordinary mobile development data")
        for arm in cfg["order"]:
            ep=trial/arm
            if not ep.exists() and n==1 and arm!="original":
                continue
            check=verified(ep)
            seals[group+"/"+arm]=digest(ep/"digests.json")
            if read(check("start.json"))["registration"]!=digest(trial/"registration.json"):
                raise ValueError("Unverified source")
            if not (ep/"private/robot/scheduler.jsonl").is_file():
                if read(check("grade.json"))["strict"]:
                    raise ValueError("Successful run without audit trail")
                continue
            records=lines(check("private/robot/scheduler.jsonl"))
            qs=lines(check("private/robot/model_calls.jsonl"))
            by={v["call"]:v for v in records if v["event"]=="receipt"}
            for i,q in enumerate(qs[:-1],1):
                if i not in by:
                    continue
                at=q["input"]["geometry"]["station"]
                cmd=(q.get("output") or {}).get("action")
                left=by[i]["remaining"]
                if (cmd!={"type":"record"} or len(left)!=1 or not at.startswith("S")
                        or not left[0].startswith("D") or (q.get("output") or {}).get("report")):
                    continue
                follow=qs[i]
                same=follow["input"]["geometry"]["station"]==at
                requested=(follow.get("output") or {}).get("action",{})
                roles.append(dict(group=group,arm=arm,start=at,owed=left[0],same_pose=same,
                    remote=at[1:]!=left[0][1:],new=by.get(i+1,{}).get("accepted"),
                    direct=requested.get("type")=="move" and requested.get("goal")==left[0],
                    duration_s=follow["return_monotonic_seconds"]-follow["dispatched_monotonic_seconds"]))
            for end in (r for r in records if r["event"]=="transit-end"):
                i=end["step"]
                start,=[v for v in records if v["event"]=="transit-start" and v["step"]==i]
                check("private/flight/flight.jsonl")
                _,actions,_=clock_data(ep)
                v,k=end["via"],end["target"]
                first,=[x for x in actions if x[2:]==("move","via-"+v) and start["t"]<=x[0]<=x[1]<=end["t"]]
                source=Path(cfg["history"])
                if digest(source)!=frozen["files"][str(source)]:
                    raise ValueError("Historical prices changed")
                h=read(source)
                if any(r["group"]>=group for r in h.get("two_released",[])):
                    raise ValueError("Unseen history leaked")
                start_time=qs[i-1]["dispatched_monotonic_seconds"]
                age=end["t"]-start_time
                if age<=0 or start_time>first[0]:
                    raise ValueError("Invalid control interval")
                # Whether the service is pending is observable. Its future
                # residual and success are not available to either price.
                final=qs[i-1]["return_monotonic_seconds"]
                pending=end["t"]<final
                prices=({key:price(h,v,k,value,cfg["policy"]) for key,value in
                         (("age",age),("reset",0.))} if pending else {})
                verdict=next((r["event"] for r in records if r["event"] in
                       ("transit-continued","transit-restore") and r["step"]==i),"no-receipt")
                transits.append(dict(group=group,arm=arm,call=i,via=v,target=k,elapsed=age,
                    still_pending=pending,prices=prices,remaining=max(0.,final-end["t"]),
                    disposition=verdict,leg_s=first[1]-first[0],history=digest(source)))
    return dict(program=digest(Path(__file__)),through=last,seals=seals,roles=roles,
                transits=transits,limits="Observed stops only. Conditional clock prices do not "
                "certify a second departure or use any unseen reply in the estimator.")


def shutters():
    from scripts.flexed_v8_released_pair_probe import ROOT,verify
    assay=verify(read(ROOT/"registration.json"))
    rows=[]
    for v in assay["rows"]:
        ep=BASE/v["group"]/"flexed"
        jobs,body,_=clock_data(ep)
        a,b,_,_=jobs[-2]
        active=[r for r in body if a<=r[0]<jobs[-1][0]]
        direct=len(v["route"])==1
        if (active[0][2:]!=("move",v["route"][0]) or active[-1][2:]!=("photo",v["route"][-1])
                or active[0][0]>=b):
            raise ValueError("Unexpected physical commitment")
        committed=active if direct else active[:1]
        delta={str(t):t-sum(max(0.,min(a+t,y)-x) for x,y,*_ in committed) for t in (3.5,6,9)}
        rows.append(dict(group=v["group"],via=not direct,old=v["equal_service_s"],committed=delta,
                         paid_s=sum(y-x for x,y,*_ in committed)))
    return rows


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--through",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    data=observe(args.through)
    if args.through>=19:
        data["calibration"]=shutters()
    write(args.out,data)
    print("All",len(data["seals"]),"observed stops",len(data["transits"]),
          "pending",sum(x["still_pending"] for x in data["transits"]))
    print("Next record roles",Counter(x["remote"] for x in data["roles"]))
    for e in data["transits"]:
        if e["still_pending"]:
            print(e["group"],e["arm"],e["remaining"],e["prices"])
