"""Close the role-clock audit before observing a new mission.

The same first response is crossed with clock pricing, earliest feasible
dispatch and fixed fewest requests. The timing audit uses no target cost
as a feature at that target's decision.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import median

from research.flexed_v8.frontier_batches import propose,forecast
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Costs,State
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_same_grant import donors,compare,SITES

PATH=Path("config/flexed_v8_mobile_16.json")


def crossed(ep,h):
    _,body,_=clock_data(ep)
    legs=[]
    spares=[]
    for k in SITES:
        photos=[b-a for a,b,event,key in body if key==k and event=="photo"]
        if len(photos)!=2:
            raise ValueError("Need a complete double exposure")
        if k!=SITES[0]:
            segments=[b-a for a,b,event,key in body if key==k and event=="move"]
            if len(segments)!=1:
                raise ValueError("Different flight itinerary")
            legs.append(segments[0]+photos[0])
        spares.append(photos[1])
    times=[s["duration"] for s in h["ordered_fronts"] if s["status"]=="two-triples"]
    if len(times)!=2:
        raise ValueError("Use both commissioned development paths")
    values=[]
    for i,j in product(range(2),repeat=2):
        q=times[i][0],times[j][1]
        values.append(dict(first=i,last=j,actual_pair=i==j,durations=q,
                    result=forecast((3,3),legs,spares,lambda k,n:q[k])))
    hardest=max(max(u) for u in times)
    return dict(swap=values,upper=forecast((3,3),legs,spares,lambda k,n:hardest),spares=spares,legs=legs)


def analyze(cfg,path):
    h=read(cfg["history"])
    options=cfg["policy"]
    p=BASE/"row-dev15/flexed"
    goals=lines(p/"private/flight/flight.jsonl")[0]["goals"]
    c=Costs(goals,h)
    changed=[]
    for src in donors():
        for delay in (0.,.055):
            for variant,name,options_ in (
                    ("without-ordered","on",dict(ordered_services=False)),("flexed","on",{}),
                    ("early-group","fewest",dict(earliest_group=True)),("without-history","fewest",{})):
                changed.append(dict(compare(h,cfg,src,name,delay=delay,**dict(options,**options_)),
                                   controller=variant))
    s=State(SITES,{},"S1",0.,710.,13,2,235.)
    decisions=[propose(s,c,options,"flexed",True) for _ in range(40)]
    ms=sorted(x["compute_s"]*1000 for x in decisions)
    exposure=median(c.shots)
    legs=[c.travel(a,b)+exposure for a,b in zip(SITES,SITES[1:])]
    paired=max(v["duration"] for v in h["adjacent_surveys"] if v["ok"])
    entry=median(v["duration"][0] for v in h["ordered_fronts"] if v["status"]=="single")
    head=max(v["duration"] for v in h["triple_surveys"])
    tail=max(v["duration"] for v in h["terminal_triples"])
    all_choices=[]
    for price in decisions[-1].get("estimates",[]):
        sizes=price["widths"]
        def service(i,k):
            return {1:entry,2:paired,3:tail if i==len(sizes)-1 else head}[k]
        all_choices.append(dict(price,calculated=forecast(sizes,legs,[exposure]*6,service)))
    return dict(code=digest(Path(__file__)),registration=digest(path),prior=digest(Path(cfg["history"])),
          controls=changed,choices=all_choices,selected=decisions[-1].get("selected"),
          benchmark=dict(samples=len(ms),median=median(ms),p95=ms[37],maximum=max(ms),
                         over=sum(v>options["compute_ms"] for v in ms)),
          swap={k:crossed(BASE/"row-dev15"/k,h) for k in ("flexed","without-history")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=analyze(read(PATH),PATH)
    write(a.out,result)
    print("complete",sum(v["complete"] for v in result["controls"]),len(result["controls"]))
    print(result["benchmark"])
    for row in result["choices"]:
        print(row["widths"],round(row["calculated"]["seconds"],3),round(row["shared_s"],3),
             round(row["ideal_s"],3),round(row["risk_delta"],6))
