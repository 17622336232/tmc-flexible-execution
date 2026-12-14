"""Separate timing of four eligible ID reads from the changed physical route.

Use sealed role-aligned service durations only. The same measured movement
and exposures occur in each cell. No interpolation of additional picture
judgments and no time credited for work not yet cleared at the release cut.
"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import product

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_pressure_flights import records
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_clocks import model


def finish(stops,legs,calls,combine,efficiency=1.):
    """A server may overlap only the next actual flight and photo."""
    if (len(stops)!=4 or len(legs)!=3 or len(combine)!=2 or
            not 0<=efficiency<=1 or min(legs)<=0):
        raise ValueError("Unmatched source and timing")
    served=[]
    for j,merge in enumerate(combine):
        k=j*2
        if merge:
            served.append((k,k+1))
        else:
            served.extend([(k,),(k+1,)])
    clock=0.
    credit=0.
    for task in served:
        if len(task)>1:
            clock+=legs[task[0]]
        name="+".join(sorted(stops[t] for t in task))
        duration=calls[name]
        if not duration>0:
            raise ValueError("Nonpositive question time")
        clock+=duration
        if task[-1]<len(legs):
            trip=legs[task[-1]]
            shared=min(duration,trip)*efficiency
            credit+=shared
            clock+=trip-shared
    return dict(seconds=clock,overlap=credit,questions=len(served))


def cross(seq,legs,paired,single):
    all_times={**paired,**single}
    entries={}
    for pattern in product((False,True),repeat=2):
        key="".join("2" if pair else "11" for pair in pattern)
        entries[key]=finish(seq,legs,all_times,pattern)
    x=entries["1111"]
    y=entries["22"]
    lost=y["seconds"]-x["seconds"]
    return dict(costs=entries,split_gain=lost,all_questions_still_s=max(0.,x["seconds"]+x["overlap"]),
             break_even_coverage=(1.-lost/x["overlap"]),
             if_both_reduced=(1.-lost/(x["overlap"]-y["overlap"])) if x["overlap"]!=y["overlap"] else None,
             best=min(entries,key=lambda k:entries[k]["seconds"]))


def compute(label):
    traces={}
    declined={}
    refs={}
    for ep,cfg in records([label]):
        refs[ep.name]=digest(ep/"digests.json")
        m=model(ep,cfg)
        if m.get("reason"):
            declined[ep.name]=read(ep/"grade.json")["failures"]
        else:
            traces[ep.name]=m
    base=traces["early-group"]
    motion=[(key,kind,z-t) for t,z,kind,key in base["action"] if key.startswith("D")]
    path=[k for k,kind,t in motion if kind=="move"]
    if (len(path)!=4 or len(set(path))!=4 or
            [(k,kind) for k,kind,t in motion]!=[(k,t) for k in path for t in ("move","photo")]
            or any(k.startswith("via-") for t,z,kind,k in base["action"])):
        raise ValueError("Not the registered direct four-item path")
    detail=[v for v in base["services"] if (base["roles"][v[-1]] or "").startswith("D")]
    paired={a:t for a,t in base["durations"].items() if a.startswith("D")}
    keys={"+".join(sorted(path[k:k+2])) for k in (0,2)}
    if len(detail)!=2 or set(paired)!=keys:
        raise ValueError("Unobserved pair or mixed query")
    legs=[sum(t for site,_,t in motion if site==k) for k in path[1:]]
    checks={}
    for name,r in traces.items():
        if r is base:
            continue
        singles={a:t for a,t in r["durations"].items() if a.startswith("D")}
        if set(singles)!=set(path):
            declined[name]=["different-bundles"]
            continue
        checks[name]=dict(source=singles,**cross(path,legs,paired,singles))
    common={}
    for x in (3.5,6.,9.):
        common[str(x)]=cross(path,legs,{k:x for k in paired},{k:x for k in path})
    cuts={}
    for name,r in traces.items():
        ep=BASE/label/name
        begin=read(ep/"result.json")["started"]
        g=read(ep/"grade.json")
        stop=max(q["returned"] for k,q in g["evidence"].items() if k.startswith("S"))
        first=next(a for a,b,z,site in r["action"] if z=="photo" and site.startswith("D"))
        if first<stop:
            continue
        home=next(a for a,b,z,site in r["action"] if z=="move" and (site=="H" or site.startswith("home-leg-")))
        cuts[name]=dict(front=stop-begin,to_first=first-stop,reads=home-first,home=begin+g["elapsed_s"]-home)
    return dict(program=digest(Path(__file__)),archives=refs,path=path,legs=legs,paired=paired,
        empirical=checks,common=common,excluded=declined,segments=cuts,
        scope="The grid runs from first D photo completion to final ID return. Observed cuts instead "
              "span first D shutter start to home flight start. Other clocks, "
              "controller setup and failures stay in the separate mission table. No assumed order grant.")


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("group")
    a.add_argument("--out",type=Path,required=True)
    c=a.parse_args()
    v=compute(c.group)
    write(c.out,v)
    for arm,r in {**v["empirical"],**v["common"]}.items():
        print(arm,r["best"],round(r["split_gain"],3),round(r["break_even_coverage"],3),
            {k:round(x["seconds"],2) for k,x in r["costs"].items()})
