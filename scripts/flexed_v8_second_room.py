"""Bound the room for one more optional stop beyond the first early shot.

Analysis only, never imported by the controller. No lane, deadline, map
or report privileges change. For an *optimistic* suffix, pictures can be
retained without limit, transferred at no cost and read in any order.
All frames have separate readings in a single slot. Travel during upload
and returning home before delivery are forbidden in this comparison.
"""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_slot_benchmark import (OPTIONAL,lines,save,PHASES,design,augmented)
from scripts.flexed_v8_live_slots import Calendar,study
from scripts.flexed_v8_slot_shutter import panels,sample

DESTINATIONS=("D1","D2","D3","D4")


def lower(pose,needed,ready,move,shot,read,upload):
    """Optimize an already revealed suffix, without assuming simultaneous reads.

    A state has one pending service and a free body. Its remaining age
    is known to this hindsight checker only. Because all reads have the
    same duration within a cell, the number of available exposures is
    sufficient. A dispatch consumed one of them before the next body step.
    """
    if not 0<=upload<=read or read<=0:
        raise ValueError("Unpriced server")

    @lru_cache(None)
    def finish(location,remaining,images,pending):
        if not remaining and not images:
            return pending+move(location,"H")
        best=float("inf")
        if images:
            best=pending+upload+finish(location,remaining,images-1,read-upload)
        for x in remaining:
            travel=move(location,x)
            action=travel+shot(x)
            after=remaining-{x}
            best=min(best,action+finish(x,after,images+1,max(0.,pending-action)))
            if images and travel and not pending:
                # Already covered by dispatch now and then moving.
                continue
            if images and travel>0. and pending>0.:
                # Submit a previously released image after arrival but
                # before the new shutter. Otherwise both return to the
                # same state and the earlier admissible dispatch dominates.
                best=min(best,max(travel,pending)+upload+finish(x,remaining,images-1,read-upload))
        return best
    kept=frozenset(needed)&frozenset(ready)
    return finish(pose,frozenset(needed)-kept,len(kept),0.)


class Clock:
    def __init__(self,clocks,n):
        self.book=Calendar(clocks,study(n)["transfer"]["scene"]).index

    def lookup(self,key):
        r=self.book[key]
        if r["layouts"]<4 or not 0<r["median_s"]<60.:
            raise ValueError("Unknown physical leg")
        return r["median_s"]

    def photograph(self,a):
        return self.lookup(("photo",a,a))

    def flight(self,a,b):
        return 0. if a==b else self.lookup(("move",a,b))

    def direct(self,a,b):
        return a!=b and not self.book["move",a,b]["indirect"]

    def first(self):
        entry=("H","S1","S2","S3","S4")
        return 6.+sum(self.photograph(k) for k in entry)+sum(self.flight(a,b) for a,b in zip(entry,entry[1:]))


def inspect(item,tape,c):
    a=item["record"]
    duration,written,full,local=PHASES[item["p"]]
    origin=item["k"]
    if origin>=0:
        full,local=tape[origin]["seconds"],tape[origin]["write_s"]
    w=full-local
    needed=frozenset(k for k,b in zip(DESTINATIONS,item["m"]) if b=="1")
    base=c.first()+local
    def future(t,pose,stored):
        return base+max(t,w)+lower(pose,needed,stored,c.flight,c.photograph,duration,written)
    first=a["action"]
    if first=="wait" or c.flight("S4",first)+c.photograph(first)>=w:
        return None
    if not c.direct("S4",first):
        raise ValueError("No direct first step")
    here=c.flight("S4",first)+c.photograph(first)
    original=future(here,first,(first,))
    if original-a["elapsed"]>.001:
        raise ValueError(("Unexplained saving",item["n"],item["m"],item["p"],original,a["elapsed"]))
    estimates={"wait":(original,original,original)}
    for second in DESTINATIONS:
        if not c.direct(first,second):
            continue
        arrival=here+c.flight(first,second)
        # Never plan to capture a rejected site after the real receipt.
        # Taking or declining the shot is free in this optimistic envelope.
        at_landing=future(arrival,second,(first,))
        no_saving=future(arrival,second,())
        both=at_landing
        if arrival<w:
            when=arrival+c.photograph(second)
            both=min(both,future(when,second,(first,second)))
            no_saving=min(no_saving,future(when,second,(second,)))
        estimates[second]=(both,at_landing,no_saving)
    return dict(known=original,timing=a["elapsed"],first=first,choices=estimates)


def evaluate(cases):
    archive=list(panels())
    clocks=augmented()
    pop=design()
    for n in OPTIONAL:
        c=Clock(clocks,n)
        for trial in ("phases","transfer"):
            selected=[v for v in cases if v["trial"]==trial and v["n"]==n]
            groups={}
            for r in selected:
                groups.setdefault((r["k"],r["p"]),[]).append(r)
            for (i,p),rows in sorted(groups.items()):
                if {q["m"] for q in rows}!=set(pop[n]):
                    raise ValueError("Missing trigger combination")
                summaries=[]
                for r in rows:
                    val=inspect(r,archive,c)
                    summaries.extend([val]*r["mask_weight"])
                values=dict(source=trial,task=n,clock=p,service=i,
                            layout=archive[i]["layout"] if i>=0 else 0)
                if all(r is None for r in summaries):
                    yield dict(values,first="closed",fixed="wait",before=0.,best_visit=0.,
                               full_information=0.,extra_shutter=0.,retention=0.,total_room=0.)
                    continue
                if any(r is None for r in summaries) or len({r["first"] for r in summaries})!=1:
                    raise ValueError("Clock treatment responds to a hidden sign")
                arms=tuple(summaries[0]["choices"])
                policy=lambda k,i:mean(r["choices"][k][i] for r in summaries)
                prior=policy("wait",0)
                fixed=min(arms,key=lambda k:policy(k,0))
                best=policy(fixed,0)
                optimistic=mean(min(x[0] for x in r["choices"].values()) for r in summaries)
                # Only the *second visit* changes between the equally ideal
                # continuations. The last column also grants perfect later recourse.
                yield dict(values,first=summaries[0]["first"],fixed=fixed,before=prior,
                    best_visit=prior-best,full_information=prior-optimistic,
                    extra_shutter=max(0.,min(policy(k,1) for k in arms)-best),
                    retention=max(0.,min(policy(k,2) for k in arms)-best),
                    total_room=mean(r["timing"] for r in summaries)-optimistic)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    cases=list(sample(lines(args.folder/"study01.jsonl"),lines(args.folder/"real01.jsonl")))
    items=list(evaluate(cases))
    save(args.prefix,"ROOM",items)
    for n in OPTIONAL:
        for setting in ("phases","transfer"):
            subset=[v for v in items if v["task"]==n and v["source"]==setting]
            if subset:
                print(n,setting,len(subset),{k:round(mean(r[k] for r in subset),4)
                      for k in ("best_visit","full_information","extra_shutter","retention","total_room")})
