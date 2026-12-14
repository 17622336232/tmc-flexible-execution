"""Freeze sensory timing/trigger priors before the first moving development arm."""
from collections import Counter
from pathlib import Path
from statistics import median
from argparse import ArgumentParser
from research.flexed_v8.mobile import Costs, State, distance, select
from research.flexed_v8.referee import read, lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write

BASE=Path("outputs/flexed-v8")


def flight_history(files):
    motion=[]
    photo=[]
    failed=[]
    for f in files:
        start=None
        home=None
        for r in lines(f):
            if r["event"]=="move_start":
                start=r
                if r["key"].startswith("home-leg-") or r["key"]=="H":
                    home=home or r
            if r["event"]=="move_failure":
                failed.append(dict(code=r.get("code"),key=r["key"]))
                start=None
            if r["event"]=="move_end":
                if not start or r["key"]!=start["key"]:
                    raise ValueError("Missing move onset")
                if home is None or r["key"]=="H":
                    a=home or start
                    motion.append(dict(returning=bool(home),meters=distance(a["origin"],r["actual"]),
                                       seconds=r["t"]-a["t"]))
                    home=None
                start=None
            if r["event"]=="camera_start":
                shot=r["t"]
            if r["event"]=="camera_end":
                photo.append(r["t"]-shot)
    return motion,photo,failed


def compile_history():
    clocks=BASE/"profile-11-typed.json"
    regions=BASE/"equipment-v4/matches.json"
    files=[BASE/("row-cal%02d"%i)/"simulation/private/robot/flight.jsonl" for i in (1,2,3)]
    legs,photos,failures=flight_history(files)
    rows=read(clocks)["medium"]
    first=[r for r in rows if r["phase"]=="entry"]
    triggers=Counter(s for r in read(regions) for s in r.get("outcomes",[]))
    if set(triggers)!={"positive","negative","timeout"}:
        raise ValueError("Unexpected terminal event")
    return dict(sources={str(f):digest(f) for f in files+[clocks,regions]},legs=legs,photos=photos,
                failures=failures,service=rows,triggers=dict(triggers),
                entry_outage=sum(not r["ok"] for r in first)/len(first),
                scope="Development priors only. Camera-only calibration, medium continuation timing and entry outage stress. Max regional crack replies for trigger sensitivity only. No target labels or elapsed time from evaluation.")


def main():
    ap=ArgumentParser()
    ap.add_argument("--save",action="store_true")
    ap.add_argument("--config",type=Path,default=Path("config/flexed_v8_mobile_01.json"))
    args=ap.parse_args()
    cfg=read(args.config)
    if args.save:
        write(Path(cfg["history"]),compile_history())
    history=read(cfg["history"])
    log=BASE/"row-cal02/simulation/private/robot/flight.jsonl"
    goals=lines(log)[0]["goals"]
    cash=Costs(goals,history)
    print("History",len(cash.legs),len(cash.home),len(cash.shots),history["failures"],history["triggers"])
    print("Median photo/ask/previous return",median(cash.shots),cash.estimate("S",2),cash.travel("S3","H"))
    for i,(at,facts,count) in enumerate([
        ("S1",{},2),("S2",{"S1":False},3),("D1",{"S1":True},3),
        ("S2",{"S1":True},3),("S3",{"S1":True,"S2":False},4),
        ("S3",{"S1":False,"S2":False},4)]):
        state=State(("S1","S2","S3"),facts,at,.002,500,8,count,150)
        out=select(state,cash,cfg["policy"])
        print(i,at,out["selected"],out["why"],round(out["compute_s"]*1000,2),
              {k:round(v["gain_s"],3) for k,v in out.get("scores",{}).items()})


if __name__=="__main__":
    main()
