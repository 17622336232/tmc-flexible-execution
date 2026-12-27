"""Fit and check a small historical model using actual accepted photos, never grades."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from research.flexed_v8.release_count import FAMILIES,fit,estimate,squared
from research.flexed_v8.mobile import claims
from scripts.flexed_v8_capacity_history import (SIX,NAMES,ROOT,read,robot,sealed,lines,digest,view,save)


LOCK="0addf77bb46a2a5346c8eaad1f6bb5e46fd3f02042eaac9263e6dbade7182c51"


def panel(n):
    base=ROOT/("row-dev%02d"%n)
    manifest=base/"registration.json"
    if digest(Path("docs/FLEXED_V8_RELEASE_PROTOCOL.md"))!=LOCK:
        raise ValueError("Modified prediction policy")
    complete=[]
    all_values=defaultdict(set)
    empty=failed=0
    for role in NAMES:
        ep=base/role
        if read(sealed(ep,"start.json"))["registration"]!=digest(manifest):
            raise ValueError("Unbound task")
        calls=lines(robot(ep,"model_calls.jsonl"))
        failed+=sum(bool(c.get("error")) for c in calls)
        if not (ep/"private/robot/scheduler.jsonl").exists():
            if len(calls)!=1 or not calls[0].get("error"):
                raise ValueError("Missing admission log")
            empty+=1
            continue
        taken={}
        for receipt in lines(robot(ep,"scheduler.jsonl")):
            if receipt["event"]!="receipt":
                continue
            if receipt.get("conflict") or receipt.get("violations"):
                raise ValueError("Conflicting receipt")
            keys=set(receipt["accepted"])&set(SIX)
            if not keys:
                continue
            q=calls[receipt["call"]-1]
            attached=view(ep,q)
            if q.get("error") or receipt["t"]<q["return_monotonic_seconds"]:
                raise ValueError("Not an accepted measurement")
            for name in keys:
                records=claims(q["output"])
                values=[r["facts"]["cracked"] for r in records if r.get("object_id")==name and
                        r.get("evidence_image_id") in receipt["source_ids"] and
                        attached.get(r["evidence_image_id"])==name and
                        type(r.get("facts",{}).get("cracked")) is bool]
                if len(set(values))!=1:
                    raise ValueError(("Unverified front",n,role,name))
                taken[name]=values[0]
                all_values[name].add(values[0])
        if set(taken)==set(SIX):
            complete.append(tuple(taken[k] for k in SIX))
    valid=bool(complete) and all(len(v)==1 for v in all_values.values()) and len(set(complete))==1
    meta=dict(task=n,complete=len(complete),missing=len(NAMES)-len(complete),no_receipts=empty,
              failed_services=failed,admit=valid,count=sum(complete[0]) if valid else None)
    return (n,complete[0]) if valid else None,meta


def history():
    values=[panel(i) for i in range(4,15)]
    return tuple(item for item,_ in values if item),[v for _,v in values]


def check():
    data,log=history()
    model,scores=fit(data)
    training=tuple(x for _,x in data)
    candidates={key:estimate(training,key) for key in FAMILIES}
    held=[]
    for n in range(15,21):
        sample,entry=panel(n)
        log.append(entry)
        if sample:
            held.append(sample[1])
    loss=[]
    for k,forecast in candidates.items():
        scores_by_row=[squared(forecast,r) for r in held]
        for j in (-1,*range(len(SIX))):
            subset=[v[j] if j>=0 else mean(v) for v in scores_by_row]
            loss.append(dict(model=k,rows=len(training),selected=k==model.method,validation=scores[k],
                         seen=j if j>=0 else "all",later_count=len(subset),later_loss=mean(subset)))
    hypothetical=[]
    for seen in range(len(SIX)):
        for count in range(seen+1):
            prefix=(True,)*count+(False,)*(seen-count)
            hypothetical.append(dict(seen=seen,count=count,**{n:p.probability(prefix) for n,p in candidates.items()}))
    return log,loss,hypothetical


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    reports,loss,forecasts=check()
    save(a.prefix,"LAYOUTS",reports)
    save(a.prefix,"BRIER",loss)
    save(a.prefix,"PRICES",forecasts)
    print([(v["model"],round(v["validation"],5),round(v["later_loss"],5)) for v in loss if v["seen"]=="all"])
