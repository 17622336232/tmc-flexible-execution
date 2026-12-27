"""Scope and stress of continuation choices after a partial, actually observed row.

The exposure-only diagnostic changes one assumption at a time. A profile-
aware lower bound is explicitly separate from any implementable controller.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_capacity_bounds import (SIX,Job,STUDIES,KINDS,PHASES,complete_sets,calendar,save)
from scripts.flexed_v8_release_fit import history,panel,fit,estimate


def span():
    for scene,early,all_at_end in STUDIES:
        for width in (3,4):
            for cut in range(6-width,width+1):
                for launch in (("G","P","W") if early else ("G","W")):
                    yield scene,early,all_at_end,Job(SIX,cut,width,early,all_at_end),launch


def actions(scores):
    return tuple(k for k in scores if k not in ("combine","separate"))


def best(row,kind):
    # An unavailable fixed *type* retains the same wait strategy.
    if kind not in ("combine","separate"):
        return kind if kind in row else "W"
    return max((k for k in row if k.startswith(kind+"-")),default="W")


def value(summary,discount):
    """Weights are over independent service profiles and observed layouts."""
    options=None
    for v,w in summary:
        if not options:
            options=dict.fromkeys(actions(v),0.)
        if actions(v)!=tuple(options):
            raise ValueError("Information after return changed an earlier action set")
        for a in options:
            options[a]+=v[a]*w
    mass=sum(w for _,w in summary)
    choice=min(options,key=options.get)
    if options["W"]-options[choice]<=mass*discount:
        choice="W"
    return choice,options[choice]/mass


def legal_receipts(job,scenario):
    scene,launch=scenario
    for time in PHASES:
        samples=complete_sets(job,calendar(scene,time),launch,False)
        for bits,before,delays in samples:
            yield time,bits,before,delays


def bounds():
    for scene,early,collective,job,launch in span():
        outcomes=list(legal_receipts(job,(scene,launch)))
        prefixes=defaultdict(list)
        ex_post=defaultdict(list)
        for time,_,seen,table in outcomes:
            prefixes[seen].append((table,1.))
            ex_post[time,seen].append((table,1.))
        def cost(groups):
            return sum(value(rows,0.)[1]*len(rows) for rows in groups.values())/len(outcomes)
        static={k:mean(v[best(v,k)] for _,_,_,v in outcomes) for k in KINDS}
        arm=min(static,key=static.get)
        yield dict(scene=scene,early=early,collective=collective,width=job.capacity,cut=job.cut,lead=launch,
                   cases=len(outcomes),**static,best=arm,fixed=static[arm],selection=cost(prefixes),
                   known_service=cost(ex_post),past_both=mean(min(v.values()) for _,_,_,v in outcomes))


def by_design(rows):
    for s,e,c in STUDIES:
        for w in (3,4):
            r=[k for k in rows if (k["scene"],k["early"],k["collective"],k["width"])==(s,e,c,w)]
            a=min(r,key=lambda v:v["fixed"])
            b=min(r,key=lambda v:v["selection"])
            yield dict(scene=s,early=e,collective=c,width=w,lead=a["lead"],cut=a["cut"],
                   fixed_rule=a["best"],fixed=a["fixed"],wait=min(v["W"] for v in r),
                   choice=b["selection"],choice_lead=b["lead"],choice_cut=b["cut"],
                   gain=a["fixed"]-b["selection"],known=min(v["known_service"] for v in r),
                   future=min(v["past_both"] for v in r))


def experiment(cells):
    train,_=history()
    model,metrics=fit(train)
    controls={"historical":model,"independent":estimate([row for _,row in train],"pooled")}
    cases={}
    table={}
    for launch in ("G","P","W"):
        for w,cut in ((3,3),(4,2),(4,3),(4,4)):
            for early in (True,False):
                if not early and launch=="P":
                    continue
                job=Job(SIX,cut,w,early)
                observations=list(legal_receipts(job,("equipment",launch)))
                total=0
                # Every service is predicted before the actual profile is
                # known. Include the whole profile set; all branches retain
                # their conditional admission irrespective of the model.
                for tag,m in controls.items():
                    options=defaultdict(list)
                    for time,bits,before,prices in observations:
                        tail=tuple(x=="1" for x in bits[cut:])
                        weight=dict(m.tails(before))[tail]
                        options[before].append((prices,weight))
                    cases[w,early,cut,launch,tag]={b:value(choice,.29)[0] for b,choice in options.items()}
                table[w,early,cut,launch]=observations
    # Only now are later, previously seen outcomes opened for diagnosis.
    held=[panel(i)[0][1] for i in range(15,21)]
    distribution=Counter("".join(str(int(b)) for b in row) for row in held)
    for (w,early,cut,launch),observations in table.items():
        for task,weights in (("later-six",distribution),("two",None),("uniform",None),("one",None),
                         ("four",None)):
            labels=("historical","independent",*KINDS)
            totals=dict.fromkeys(labels,0.)
            tally=Counter()
            total=0
            for phase,bits,before,r in observations:
                if task in ("one","two","four") and bits.count("1")!={"one":1,"two":2,"four":4}[task]:
                    continue
                freq=1 if weights is None else weights[bits]
                if not freq:
                    continue
                for label in labels:
                    key=cases[w,early,cut,launch,label][before] if label in controls else best(r,label)
                    if label=="historical":
                        tally[key]+=freq
                    totals[label]+=freq*r[key]
                total+=freq
            costs={k:v/total for k,v in totals.items()}
            strong=min(KINDS,key=costs.get)
            yield dict(mix=task,width=w,early=early,cut=cut,lead=launch,units=total,**costs,
                   vs_independent=costs["independent"]-costs["historical"],best_rule=strong,
                   vs_fixed=costs[strong]-costs["historical"],modes=" ".join(
                       "%s=%d"%(k,v) for k,v in sorted(tally.items())))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    rows=list(bounds())
    save(args.prefix,"DIRECT",rows)
    save(args.prefix,"FAMILY",by_design(rows))
    save(args.prefix,"CONDITIONS",experiment(rows))
    print("Legal continuations",sum(r["cases"] for r in rows))
