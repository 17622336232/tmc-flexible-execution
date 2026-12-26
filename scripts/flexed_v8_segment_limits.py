"""What would a two- or three-view first service have to cost?

No new read. A threshold is a property of a pair of historical clocks.
It is NOT a service prediction. This joins paths at the fourth primary
position, before any use of detail activations, recovery or home travel.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
from research.flexed_v8.panel_timing import typed,valid_shape,service_span
from research.flexed_v8.release_context import gate
from scripts.flexed_v8_context_measure import context,POSITIONS,platform,legs,snapshots,save

HURDLE=.25+.04


def thresholds(single,group,walk,write):
    """Needed service total at a fixed write time, allowing all intervening legs.

    2+2 assumes equal durations and writes in both new services.
    3+1 and 1+3 retain the measured last or first single respectively.
    max(w, L-d) is the exposed time of the initial service before a
    second dispatch after d seconds of physical work.
    """
    if (not valid_shape(single,4,48.) or not valid_shape(group,1,48.)
            or len(walk)!=3 or not all(isfinite(v) and v>=0 for v in (*walk,write))
            or write>=48.):
        raise ValueError("Unmeasured reference clock")
    each=service_span(single,walk)
    together=group["duration"][0]
    target=min(each,together)-HURDLE
    last=single["duration"][-1]
    first=max(single["write_s"][0],single["duration"][0]-sum(walk))
    two=min(target-write,(target+sum(walk[1:]))*.5)
    three=(target-last+walk[-1]) if target-last>write else 0.
    return dict(separate=each,joint=together,write=write,
                two_two=max(write,two),three_one=max(write,three),
                one_three=max(write,target-first))


def series():
    clocks=platform()
    for r in dict(snapshots())["before-new"]["series"]:
        i=POSITIONS[int(r["block"][5:])]
        sensor,scene=context(i)
        a,b=([q for q in r[name] if typed(q)] for name in ("each","together"))
        if not a or not b:
            continue
        samples=list(product(a,b))
        paired=[(x,y) for x,y in samples if x["status"]==y["status"]=="complete"]
        if r["disagreement"] or any(sorted(map(str,x["values"]))!=sorted(map(str,y["values"]))
                                     for x,y in paired):
            raise ValueError("Different observed state")
        for write in ("zero","observed","plus-one"):
            values=[thresholds(x,y,legs(clocks,scene),0. if write=="zero" else
                               y["write_s"][0]+(write=="plus-one")) for x,y in paired]
            def avg(key):
                return mean(v[key] for v in values) if values else None
            yield dict(position=i,field=r["field"],release=gate(sensor),assumption=write,
                       pairs=len(samples),complete=len(values),
                       **{key:avg(key) for key in ("separate","joint","write","two_two","three_one","one_three")},
                       impossible31=mean(float(v["three_one"]<=v["write"]) for v in values) if values else None)


def totals(data):
    d=defaultdict(list)
    for r in data:
        d[r["field"],r["release"],r["assumption"]].append(r)
    for (field,release,test),group in sorted(d.items()):
        ok=[v for v in group if v["complete"]]
        def maybe(key):
            return mean(v[key] for v in ok) if ok else None
        yield dict(field=field,release=release,writes=test,layouts=len(group),both=len(ok),
                   unaccepted=sum(v["pairs"]-v["complete"] for v in group),
                   **{key:maybe(key) for key in ("separate","joint","write","two_two","three_one",
                                                "one_three","impossible31")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    name=p.parse_args().prefix
    result=list(series())
    table=list(totals(result))
    save(name,"STAGE",result)
    save(name,"LIMITS",table)
    for v in table:
        if v["writes"]=="observed":
            print(v["field"],v["release"],v["layouts"],v["both"],
                  [round(v[key],3) if v[key] is not None else None for key in ("separate","joint","write",
                                     "two_two","three_one","one_three","impossible31")])
