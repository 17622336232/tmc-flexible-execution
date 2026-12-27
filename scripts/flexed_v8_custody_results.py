"""Separate real historical flights from controlled and public-law sensitivity."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_custody_missions import (CASES,SELECTED,ARMS,live,checked,cost,digest,
                                               lines,visible,save)
from scripts.flexed_v8_custody_papers import PAPERS,NEGATIVE,factual,jobs,key
from scripts.flexed_v8_design_support import design

TOTAL=("recorded","known-first","local","retain",*PAPERS)
MAIN="b89c1624f2400c294002ebc54bbf7d9741eb95f4065280e454e5c0d0696c1dbf"
COMP="3f1f68a7c6861fee18a8f27142ece5e4a43ee5a0f92dfc3405261d6eccf2ee36"


def archive(home):
    paths=home/"matched01.jsonl",home/"papers01.jsonl"
    if tuple(map(digest,paths))!=(MAIN,COMP):
        raise ValueError("Source assignments differ")
    values=checked(lines(paths[0]))
    others=lines(paths[1])
    if list(map(key,others))!=list(jobs()):
        raise ValueError("Missing comparison")
    for r in others:
        n,s,t,a=key(r)
        old=values[n,s,t,"recorded"]
        if (r["actual_requests"] or not r["complete"] or r.get("missing") or r.get("thin")
                or set(sum(r["observed"],[]))!=set(old["goals"]) or
                r.get("reported")!=old.get("reported") or r["exposures"]!=old["fields"]):
            raise ValueError("Unpaired branch coverage or missing support")
        values[n,s,t,a]=r
    return values


def weights(n):
    """Only the analyst knows the design. Never called during a control."""
    public=design()
    roles={55:82,62:83,63:85,68:83,69:85,79:86,85:85}
    data=[v for v in public[roles[n]] if v[:3]==visible(n)]
    if not data:
        raise ValueError("Missing support for this history")
    return sum(v[-1]=="1" for v in data)/len(data)


def summary(values,names=ARMS+PAPERS):
    for n in ("main",*CASES):
        cases=SELECTED if n=="main" else (n,)
        for label in ("balanced","design"):
            cells=[(i,s,t) for i,s,t in product(cases,(0,1),live.PHASES)]
            p={k:weights(k) if label=="design" else .5 for k in cases}
            def pr(i,s,t):
                return (p[i] if s else 1.-p[i])/(len(cases)*len(live.PHASES))
            if abs(sum(pr(*x) for x in cells)-1.)>1.e-8:
                raise ValueError("Missing or duplicated probability")
            def task(a,z):
                return sum(pr(*x)*z(values[x+(a,)]) for x in cells)
            def signed(a,b):
                return task(a,cost)-task(b,cost)
            for a in names:
                def avg(k):
                    return task(a,lambda r:r[k])
                yield dict(task=n,panel=label,p_last=mean(p.values()),method=a,positions=len(cells),
                  supported=sum(pr(*x)>0 for x in cells),capped=task(a,cost),
                  completion=avg("complete"),wait=avg("wait"),movement=avg("travel"),
                  calls=avg("calls"),photos=avg("shots"),
                  vs_local=signed("local",a),vs_known=signed("known-first",a),
                  vs_srdrone=signed("srdrone",a),vs_typefly=signed("typefly",a),
                  best_first=task(a,lambda r:r.get("best_first_s",cost(r))),
                  simultaneous=sum(pr(*x) for x in cells if all(cost(values[x+(a,)])+.05<
                        cost(values[x+(b,)]) for b in PAPERS)))


def breakpoints(values):
    for n in CASES:
        def avg(arm,sign):
            return mean(cost(values[n,sign,t,arm]) for t in live.PHASES)
        fixed={a:mean(avg(a,s) for s in (0,1)) for a in ARMS if a!="recorded"}
        for other in ("known","known-first","wait","retain"):
            a,b=(avg(other,v)-avg("local",v) for v in (0,1))
            threshold=-a/(b-a) if abs(b-a)>1.e-7 and a*b<=0. else None
            yield dict(group=n,versus=other,negative=a,positive=b,switch=threshold,
                 design_positive=weights(n),fixed=min(fixed,key=fixed.get),best_fixed=min(fixed.values()),
                 future_sign=mean(min(avg(k,s) for k in fixed) for s in (0,1)),
                 future_both=mean(min(cost(values[n,s,t,k]) for k in fixed)
                           for s,t in product((0,1),live.PHASES)))


def old_rows():
    original=[v for v in factual() if v["main"]]
    winners={n for n in SELECTED if all(v["status"] for v in original if v["group"]==n)}
    for m in ("original","srdrone","typefly","flexed"):
        data=[v for v in original if v["method"]==m]
        good=[r for r in data if r["group"] in winners]
        yield dict(method=m,n=len(data),success=sum(r["status"] for r in data),
             capped=mean(r["capped"] for r in data),real_elapsed=mean(r["elapsed"] for r in data),
             wait=mean(r["wait"] for r in data),calls=mean(r["requests"] for r in data),
             common=len(good),common_elapsed=mean(r["elapsed"] for r in good),
             common_wait=mean(r["wait"] for r in good),common_calls=mean(r["requests"] for r in good))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("home",type=Path)
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    values=archive(args.home)
    totals=list(summary(values))
    for tag,rows in (("REFERENCE",list(old_rows())),("CROSS",totals),("CUTS",list(breakpoints(values)))):
        save(args.prefix,tag,rows)
    for v in totals:
        if v["task"]=="main":
            print(v["panel"],v["method"],*(round(v[k],3) for k in ("capped","wait","calls","simultaneous")))
