"""Finite, no-service factor controls for the named-search experiment."""
from argparse import ArgumentParser
from itertools import permutations
from pathlib import Path
from statistics import mean

from research.flexed_v8.history import digest
from research.flexed_v8.inspection import stations
from research.flexed_v8.referee import read
from research.flexed_v8.search_effects import EventClock,Permissions,paths
from scripts.flexed_v8_diagnostics import write


def contrasts(order,goals,history,policy,durations):
    # All arms below represent deliberately constructed permissions.
    # No archived GPT response is given an extra permission.
    yes=Permissions(True,True,True)
    def run(m,q,grant=yes):
        return paths(order,goals,history,policy,durations,grant,mode=m,service=q)
    return dict(ordinary=run("off","control"),advance=run("registered","control"),
                uncertain=run("uncertain","control"),reading=run("off","read"),
                reading_advance=run("registered","read"),
                reading_uncertain=run("uncertain","read"),
                extra_submit=run("off","control",Permissions(True,True,False)))


def critical(rows):
    # Only compare identical origins, targets and service conditions.
    pairs=(("ordinary","advance"),("ordinary","uncertain"),("advance","uncertain"),
           ("ordinary","reading"),("reading","reading_advance"),
           ("reading","reading_uncertain"),("extra_submit","ordinary"))
    results={}
    for base,test in pairs:
        gains=[x[base]["restricted_s"]-x[test]["restricted_s"] for x in rows]
        results[base+"-vs-"+test]=dict(mean_saved_s=mean(gains),
            win=sum(z>1.e-6 for z in gains),tie=sum(abs(z)<=1.e-6 for z in gains),
            lose=sum(z< -1.e-6 for z in gains),min_s=min(gains),max_s=max(gains))
    return dict(conditions=len(rows),contrasts=results,
                effects={m:dict(fail=sum(not r[m]["completed"] for r in rows),
                           mean_s=mean(r[m]["restricted_s"] for r in rows),
                           post_hit_hops=sum(r[m]["unused_hop_s"]>0 for r in rows),
                           used=sum(bool(r[m]["committed"]) for r in rows)) for m in rows[0] if m not in ("scene","order","rank")})


def measure():
    cfg=read("config/flexed_v8_cross_12.json")
    src=Path(cfg["history"])
    history=read(src)
    if any(digest(Path(p))!=value for p,value in history["sources"].items()):
        raise ValueError("Historical motion and service sources changed")
    policy=cfg["policy"]
    counts={}
    cases={}
    scenarios={"same-six":(6.,6.),"same-short":(3.5,3.5),"same-long":(9.,9.),
               "shorter-reading":(9.,6.),"longer-reading":(6.,9.)}
    for label,(full,reading) in scenarios.items():
        clocks=EventClock(6.,(full,)*4,(reading,)*4,6.)
        block=[]
        for scene in ("campus","warehouse"):
            goals=dict(stations(scene,4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
            for order in permutations(("S1","S2","S3","S4")):
                grid=contrasts(order,goals,history,policy,clocks)
                for i in range(4):
                    r={k:v[i] for k,v in grid.items()}
                    if full==reading and any(r[a]!=dict(r[b],read_only=False) for a,b in
                            (("ordinary","reading"),("advance","reading_advance"),("uncertain","reading_uncertain"))):
                        raise ValueError("An interface changed timing at equal cost")
                    block.append(dict(scene=scene,order=order,rank=i+1,**r))
        if len(block)!=192:
            raise ValueError("Missing condition")
        cases[label]=block
        counts[label]={"all":critical(block)}
        for i in range(1,5):
            counts[label][str(i)]=critical([r for r in block if r["rank"]==i])
        for scene in ("campus","warehouse"):
            counts[label][scene]=critical([r for r in block if r["scene"]==scene])
    return dict(history=digest(src),clock_scenarios=scenarios,summary=counts,cases=cases,sends=0,
                scope="No model, no new flight, no real authority or claim about inference quality. Event costs only.")


if __name__=="__main__":
    import json
    p=ArgumentParser()
    p.add_argument("mode",choices=("save","verify"))
    p.add_argument("out",type=Path)
    args=p.parse_args()
    result=json.loads(json.dumps(measure(),allow_nan=False))
    if args.mode=="save":
        write(args.out,result)
    elif result!=read(args.out):
        raise ValueError("Changed factor study")
    for label,s in result["summary"].items():
        print(label,{k:round(v["mean_s"],3) for k,v in s["all"]["effects"].items()})
