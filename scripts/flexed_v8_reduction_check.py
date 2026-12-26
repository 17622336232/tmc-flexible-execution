"""A/B the calculation only on the very same *visible* decision states.

The time box is removed for this arithmetic identity test only. Actual
episodes keep their 40 ms stop, including ones that run out of time.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from math import inf,ceil
from pathlib import Path
from statistics import mean,median
from time import perf_counter
from unittest.mock import patch

from scripts import flexed_v8_window_control as work
from scripts.flexed_v8_window_control import select,prior,snapshots,TASKS,save_table,calibrated,mission


def quotes(platform):
    bank=dict(snapshots())["before-second"]
    for n in TASKS:
        h=prior(n-7,bank)
        for mask in product((False,True),repeat=3):
            cases=[]
            def save(plan,known,later,frame,schema,costs,opt,age,allowed,**kw):
                # Capture public data only, not the evolving schedule or
                # the future simulated receipt. Start from a cold cost cache.
                from research.flexed_v8.mobile import Costs
                def copy():
                    x=Costs(costs.goals,costs.prior)
                    for name in ("legs","home","fresh_front","previous_legs","shots"):
                        setattr(x,name,list(getattr(costs,name)))
                    x.initial_legs=costs.initial_legs
                    return x
                args=(plan,dict(known),later,frame,schema)
                cases.append((args,(copy(),copy()),opt,age,allowed,dict(kw,until=inf)))
                return select(*args,costs,opt,age,allowed,**kw)
            with patch.object(work,"select",save):
                mission(n,mask+(False,),"ordinary",h,platform)
            for args,both,opt,age,allowed,kw in cases:
                result={}
                for flag in ((False,True) if sum(mask)%2 else (True,False)):
                    start=perf_counter()
                    v=select(*args,both[int(flag)],dict(opt,local_reduction=flag),age,allowed,**kw)
                    elapsed=perf_counter()-start
                    v.pop("compute_s",None)
                    result[flag]=v,elapsed
                a,t=result[False]
                b,u=result[True]
                if a!=b:
                    raise ValueError("Diverged costs or decisions")
                yield dict(group=n,old=t,new=u,rows=a.get("support",0),programs=len(a["scores"]))


def aggregate(rows):
    for n in (*TASKS,"all"):
        values=[r for r in rows if n=="all" or n==r["group"]]
        for cost in ("old","new"):
            timings=sorted(v[cost]*1000 for v in values)
            yield dict(group=n,version=cost,decisions=len(values),alternatives=sum(v["programs"] for v in values),
                       mean_ms=round(mean(timings),5),median_ms=round(median(timings),5),
                       p95_ms=round(timings[ceil(.95*len(timings))-1],5),
                       max_ms=round(max(timings),5),over_40=sum(t>40. for t in timings))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    summary=list(aggregate(list(quotes(calibrated()))))
    save_table(a.destination,summary)
    print(summary[-2:])
