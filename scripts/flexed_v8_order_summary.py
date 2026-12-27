"""Summarize complete programs without giving unobserved branches synthetic prices."""
from argparse import ArgumentParser
from statistics import mean
from itertools import product
from pathlib import Path

from scripts.flexed_v8_order_tape import (key,prepare,digest,lines,ARMS2,ARMS)
from scripts.flexed_v8_order_receipts import reconstruct,comparisons,aggregate,save

SHA=("9b53235e95861d876ebc2808553069576c932461fb111be5cfe923a91ccdb04a",
     "a79ad7b2bb93b1b2854f275442ea5e50ef5e562afd0bcd6225e2f405bf669b0e",
     "ac0497187488871f35e99ee7154c71883a0200f76b78224acf9c9a14b68209af")


def read(home):
    _,local,jobs=prepare(home)
    batches=[]
    for i,expected in enumerate(SHA,1):
        path=home/("control%02d.jsonl"%i)
        if digest(path)!=expected:
            raise ValueError("Unrecognized source")
        rows=lines(path)
        if [key(r) for r in rows]!=jobs or any(r["actual_requests"] for r in rows):
            raise ValueError("Not the same registration")
        current={}
        for r in rows:
            k,n,a,p,b=key(r)
            if r["complete"]:
                history=[list(s.views) for s in local[n,a][1]]
                if (r["asked"]!=history or r["calls"]!=len(history)+1 or r["legs"][-1]!="H"
                   or r["elapsed"]>720 or r["travel"]>240 or r.get("clipped")):
                    raise ValueError("Unsupported tape position")
            current[n,a,b]=r
        batches.append(current)
    return batches


def detail(before,old,data):
    for k,q in data.items():
        x,y=before[k],old[k]
        if q.get("onsite") is not True or not q["complete"]:
            raise ValueError("Not an observed whole program")
        n,a,b=k
        if not y["complete"]:
            if not (q["onsite_resets"]==1 and y.get("error")=="different-attachment-role"):
                raise ValueError("Outside re-acquisition scope")
        native=data[n,a,"native"]
        wait=data[n,a,"wait"]
        if a=="typefly" and native["elapsed"]>wait["elapsed"]+.01:
            raise ValueError("Unaccounted departure")
        fields=("elapsed","wait","calls","travel","shots","P","G","timely","used",
                "cpu_ms","peak_ms","clipped","cancelled","onsite_resets")
        yield dict(template=q["template"],task=n,reader=a,program=q["program"],control=b,
                  adapter_failed=not x["complete"],before=y["complete"],
                  restriction=y.get("error",""),after=q["complete"],clock_match=q["asked"]==native["asked"],
                  compared=not y["complete"] or all(y[j]==q[j] for j in
                  ("asked","legs","shots","calls","P","G","timely","used")),
                  vs_wait=wait["elapsed"]-q["elapsed"],vs_original=native["elapsed"]-q["elapsed"],
                  **{j:q.get(j) for j in fields})


def slices(data):
    for template in ("all",*sorted({v["template"] for v in data.values()})):
        for shape in ("both","batch-asc","batch-desc"):
            keys=sorted(n for (n,a,b),r in data.items() if (a,b)==("srdrone","native")
                         and template in ("all",r["template"]) and shape in ("both",r["program"]))
            if keys:
                yield template,shape,keys


def averages(data):
    for k,s,ns in slices(data):
        for a,c in product(ARMS,ARMS2):
            q=[data[n,a,c] for n in ns]
            def avg(tag):
                vals=[v[tag] for v in q]
                return mean(vals) if None not in vals else None
            yield dict(template=k,sweep=s,reader=a,policy=c,positions=len(ns),
                       seconds=avg("elapsed"),wait=avg("wait"),movement=avg("travel"),photos=avg("shots"),
                       calls=avg("calls"),early=avg("P"),other=avg("G"),used=avg("used"),
                       timely=avg("timely"),cpu_ms=avg("cpu_ms"),reacquired=sum(v.get("onsite_resets",0) for v in q))


def compare(data):
    """Horizontal contrasts only. No randomization or future-dependent option selection."""
    for k,s,ns in slices(data):
        for i,u in product(ARMS2,repeat=2):
            early=[data[n,"typefly",i] for n in ns]
            late=[data[n,"srdrone",u] for n in ns]
            def gap(tag):
                return [x[tag]-y[tag] for x,y in zip(early,late)]
            g=gap("elapsed")
            leads=[data[n,"typefly","wait"]["elapsed"]-data[n,"typefly","native"]["elapsed"] for n in ns]
            yield dict(template=k,sweep=s,immediate=i,together=u,n=len(ns),saving=mean(g),
                   win=sum(x>.05 for x in g),loss=sum(x<-.05 for x in g),least=min(g),most=max(g),
                   waiting=mean(gap("wait")),travel=mean(gap("travel")),calls=mean(gap("calls")),
                   other_keeps_lead=mean(g)-(mean(leads) if i!="native" else 0.),
                   lead_sensitivity=mean(leads))


def main(home,prefix):
    batches=read(home)
    clauses=list(detail(*batches))
    data=batches[-1]
    roles,costs,book=reconstruct(home)
    entries=list(comparisons(roles,costs,book))
    for label,values in (("QUESTIONS",clauses),("MEANS",list(averages(data))),
                         ("GAPS",list(compare(data)))):
        save(prefix,label,values)
    for variant in ("native","wait","advance","learned","photo"):
        z=next(r for r in compare(data) if r["template"]=="all" and r["sweep"]=="both"
               and r["immediate"]==r["together"]==variant)
        print(variant,z["win"],round(z["saving"],3),round(z["other_keeps_lead"],3))
    print("unintended differences",sum(not r["compared"] for r in clauses))
    print("unknown",[(r["template"],r["tree"],r["full"],r["incomplete"])
          for r in aggregate(entries) if r["possible"]])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("home",type=Path)
    p.add_argument("prefix",type=Path)
    opt=p.parse_args()
    main(opt.home,opt.prefix)
