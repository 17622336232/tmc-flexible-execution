"""Independent endpoint, timing, action and causal-prefix checks on sealed trials."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_six_trials import STUDIES,digest,lines,check
from scripts.flexed_v8_shared_batch import compile_all,cases,save
from scripts.flexed_v8_capacity_history import SIX

FILES={"primary02":"dc19d738c1273576a2b5e184e324dd2ddac9f287abc33f02afccb8de7d7b4b89",
       "pressure01":"ac59dc186fc504297306442978c50086461c3612f10d611f4f5f9203acd068fd",
       "narrow01":"2d4ec0d980a2ac15e51d3aee8c4321c84905081cdb702ebb96b91ea3c54a18bf",
       "extra01":"c031e6de70fb4320cc0874e6084b033e4a08469a1e6248955e6265e3844c9d09",
       "compact01":"770e5e4e1d86e8ad5f524b3e11011ea08c9c4cdfb87f5455e12aff251c28ccd3"}


def family(r):
    return r["scene"],r["early"],r["collective"]


def read(root):
    for name,h in FILES.items():
        path=root/(name+".jsonl")
        if digest(path)!=h:
            raise ValueError("Different trial set")
        rows=lines(path)
        layer=name[:-2]
        if layer in ("extra","compact"):
            actual=[(*family(v),v["mask"],v["arm"]) for v in rows]
            variants,_=compile_all(compact=layer=="compact",factor=layer=="compact")
            if actual!=list(cases(variants)):
                raise ValueError("Emission coverage changed")
        else:
            check(layer,rows,True)
        for r in rows:
            r["layer"]="primary" if layer in ("extra","compact") else layer
            if layer in ("extra","compact"):
                r["profile"]="ordinary"
            yield r


def verify(row,seen):
    if (not row["complete"] or row.get("clipped") or row["elapsed"]>720
            or row["calls"]>14 or row["travel"]>240 or row["calls"]!=len(row["asked"])+1
            or not 0<=row["used"]<=row["early_shots"]
            or row["early_shots"] and not row["early"]):
        raise ValueError("Endpoint failure, report missing case before aggregation")
    read=set()
    want=set(SIX)|{"D"+str(i) for i,b in enumerate(row["mask"],1) if b=="1"}
    for j,packet in enumerate(row["asked"]):
        if not 1<=len(packet)<=row.get("width",4) or set(packet)&read or len(set(packet))!=len(packet):
            raise ValueError("Missing or repeated exposure")
        for site in packet:
            if site[0]=="D" and ("S"+site[1:] not in read or
                                row["collective"] and not set(SIX)<=read):
                raise ValueError("Self-authorized image")
        read.update(packet)
    if read!=want or len(read)!=row["rows"]:
        raise ValueError("Incomplete delivery")
    # Compare the same observer's prefix over *every* unseen suffix. A
    # launch in the no-window case is separately forbidden below.
    if row["layer"]=="primary" and row.get("policy"):
        for j,(issued,known,choice,reason,target,prob) in enumerate(row["policy"][:2]):
            key=family(row),row["arm"],j,tuple(tuple(v) for v in known)
            record=issued,choice,reason,target,prob
            if seen.setdefault(key,record)!=record:
                raise ValueError(("Unobserved result changed an earlier departure",key))
    if row["profile"]=="no-window" and (row["P"] or row["G"]):
        raise ValueError("Action issued before upload completion")


def summary(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["layer"],row["profile"],family(row),row["arm"]].append(row)
    for (layer,clock,(s,e,c),mode),trials in groups.items():
        def avg(k):
            return mean(q.get(k,0.) for q in trials)
        yield dict(layer=layer,clock=clock,scene=s,early=e,collective=c,arm=mode,units=len(trials),
             complete=sum(q["complete"] for q in trials),seconds=avg("elapsed"),calls=avg("calls"),
             wait=avg("wait"),overlap=avg("overlap"),travel=avg("travel"),pictures=avg("shots"),
             opportunities=sum(q["early_shots"] for q in trials),used=sum(q["used"] for q in trials),
             optimistic_start=mean(q.get("best_first_s",q["elapsed"]) for q in trials),
             decision_ms=avg("cpu_ms") if "cpu_ms" in trials[0] else None,
             peak=max((q.get("peak_ms",0.) for q in trials),default=0.) or None,
             local_ms=avg("engine_ms"))


def aggregates(table):
    groups=defaultdict(list)
    for q in table:
        groups[q["layer"],q["clock"],q["arm"]].append(q)
    for (layer,clock,mode),entries in groups.items():
        if len({family(v) for v in entries})!=len(entries):
            raise ValueError("One vote per task family")
        keep=("seconds","calls","wait","overlap","travel","pictures","optimistic_start","local_ms")
        values={k:mean(v[k] for v in entries) for k in keep}
        yield dict(layer=layer,clock=clock,arm=mode,families=len(entries),
             units=sum(v["units"] for v in entries),**values,
             cpu_ms=mean(x["decision_ms"] for x in entries) if entries[0]["decision_ms"] else None,
             peak_ms=max((v["peak"] or 0 for v in entries)) or None)


def contrast(rows):
    # Group by the number required after evaluation. No count is sent to a planner.
    by_key=defaultdict(dict)
    for r in rows:
        by_key[r["layer"],r["profile"],family(r),r["mask"]][r["arm"]]=r
    choices=[]
    counter=defaultdict(list)
    for (layer,clock,cat,mask),jobs in by_key.items():
        p=jobs["experience"]
        if any(p[k]!=jobs["generic"][k] for k in ("legs","asked","policy","stages")):
            raise ValueError(("Different equally informed departure",layer,clock,cat,mask))
        if layer!="primary" or cat[0]!="equipment":
            continue
        mode=p["policy"][1]
        record=dict(early=cat[1],mask=mask,seen=mask[:4],release=mask.count("1"),
                    selected=mode[2],target=mode[4],estimated=mode[5],used=p["used"],
                    **{a:jobs[a]["elapsed"] for a in ("wait","forward","independent","prefetch","experience")})
        choices.append(record)
        for n in ("all",record["release"]):
            counter[cat[1],n].append(record)
    data=[]
    for (early,count),trials in counter.items():
        stats={k:mean(v[k] for v in trials) for k in ("wait","forward","independent","prefetch","experience")}
        data.append(dict(early=early,positive=count,cells=len(trials),**stats,
                 gain_p=stats["prefetch"]-stats["experience"],gain_prior=stats["independent"]-stats["experience"]))
    return choices,data


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("prefix",type=Path)
    args=a.parse_args()
    retained=list(read(args.prefix.parent))
    visible={}
    for r in retained:
        verify(r,visible)
    choices,counts=contrast(retained)
    table=list(summary(retained))
    save(args.prefix,"TASKS",table)
    save(args.prefix,"TOTAL",aggregates(table))
    save(args.prefix,"ACTION",choices)
    save(args.prefix,"COUNTS",counts)
    p=[r for r in retained if r["layer"]=="primary" and r["arm"]=="experience"]
    print("verified",len(retained),"prefixes",len(visible),"after first",Counter(str(r["stages"]) for r in p),
          "next",Counter(r["policy"][1][2] for r in p))
