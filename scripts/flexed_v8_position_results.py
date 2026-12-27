"""Prespecified design mass, with unweighted physical opportunities reported separately."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_position_missions import (design,PHASES,CAMPUS,FIXTURES,MODES,
                    order,plans,old_programs,COLUMNS,lines,digest)
from scripts.flexed_v8_bundle_results import panel

REFERENCES=("automatic","srdrone","typefly","reverse-srdrone","reverse-typefly")
ACTIVE=("wait","prefetch","closest","mean","adaptive")


def old_fit(old):
    return {(n,m,f,t,a):panel(old,(n,m,f,t),a)
            for n,m,f,t,k in old if k=="automatic" for a in REFERENCES}


def join(source,rows,methods=MODES):
    keys=[tuple(r[k] for k in COLUMNS) for r in rows]
    if keys!=list(order(methods)) or len(set(keys))!=len(rows):
        raise ValueError("Missing or substituted control")
    data=old_fit(source)
    for key,r in zip(keys,rows):
        if r["actual_requests"]:
            raise ValueError("Not a local control")
        if not r["complete"]:
            data[key]=r
            continue
        if (r["legs"][-1]!="H" or r["calls"]>14 or r["elapsed"]>720 or
                bool(r["position"])!=bool(r["then"]) or r["hidden"]<0 or
                r["phase"]=="no-window" and (r["position"] or r["prices"]) or
                not r["same_fields"] or len(set(r["release"].split()))!=r["fields"]):
            raise ValueError(("Invalid delivery or authority",key))
        data[key]=r
    return data


def measure(rows):
    valid=[v for v in rows if v["complete"]]
    def avg(k):
        return mean(v[k] for v in valid) if valid else None
    return dict(accepted=len(valid)/len(rows),
                capped=mean(v["elapsed"] if v["complete"] else 720. for v in rows),
                elapsed=avg("elapsed"),wait=avg("wait"),travel=avg("travel"),calls=avg("calls"),
                stops=mean(bool(v.get("position")) for v in rows),
                hidden=mean(v.get("hidden",0.) for v in rows),
                questions_changed=mean(not v.get("same_questions",True) for v in rows),
                thin=mean(bool(v.get("thin") or v.get("missing")) for v in rows),
                local_ms=mean(v.get("checks_ms",0.) if v.get("strategy") else 0. for v in rows))


def population(data,methods=ACTIVE):
    bank=design()
    for n,masks in bank.items():
        for phase in ("all",*PHASES):
            cells=list(product(masks,FIXTURES if n in CAMPUS else ("",),
                         PHASES if phase=="all" else (phase,)))
            for method in (*REFERENCES,*methods):
                qs=[data[n,m,f,t,method] for m,f,t in cells]
                yield dict(task=n,clock=phase,method=method,cells=len(set(cells)),**measure(qs))


def total(values):
    by=defaultdict(list)
    for r in values:
        by[r["clock"],r["method"]].append(r)
    for (phase,m),rows in by.items():
        if len(rows)!=7:
            raise ValueError("One vote per task")
        out=dict(clock=phase,method=m)
        for k in rows[0]:
            if k not in ("task","clock","method"):
                out[k]=mean(v[k] for v in rows) if all(v[k] is not None for v in rows) else None
        yield out


def status(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["task"],r["strategy"]].append(r)
    for (n,m),values in sorted(by.items()):
        events=[e for v in values for e in v.get("events",[]) if e["kind"]=="quote"]
        signatures=[v["position"] for v in events]
        yield dict(task=n,mode=m,n=len(values),complete=sum(v["complete"] for v in values),
            proposals=len(events),eligible=sum(bool(q["poses"]) for q in signatures if "poses" in q),
            priced=sum(q["check"]=="evaluated" for q in signatures),
            blocked=sum(q["check"]=="no-bound-stop" for q in signatures),
            unknown=sum(q["check"].startswith(("unpriced","unsupported")) for q in signatures),
            change=sum(q.get("selected","") in ("S1","S2","S3","S4") for q in signatures),
            actual=sum(bool(v.get("position")) for v in values),
            arrived_H=sum(v.get("then")=="H" for v in values),
            timeout=sum(v.get("clipped",0) for v in values),
            computational_max_ms=1000*max((e["elapsed"] for e in events),default=0.))


def stable(data,methods=ACTIVE):
    """Count decision differences at identical visible prefixes.

    Pricing time can legitimately change a dispatch. Report it rather
    than treating repeated fixtures as independent examples.
    """
    buckets=defaultdict(list)
    for (n,m,f,t,a),r in data.items():
        if a not in methods or not r.get("complete"):
            continue
        prior=data[n,m,f,t,"automatic"]
        for v in r["events"]:
            if v["kind"]!="quote":
                continue
            tag=v["position"]
            q=tuple(tuple(z) for z in r["observed"][:v["step"]-1])
            head=(n,t,a,v["step"],tag["at"],tuple(sorted(v["visible"].items())),
                  tuple(v["outstanding"]),q,round(tag["age"],3),tag["base"])
            buckets[head].append((v,r,prior))
    for j,(key,items) in enumerate(buckets.items()):
        n,t,a,step,at,vis,*_=key
        choices=Counter((q["position"].get("selected","-"),q["position"]["check"]) for q,_,_ in items)
        issued=Counter(row["position"] or "-" for _,row,_ in items)
        durations=[p["elapsed"]-r["elapsed"] for _,r,p in items]
        yield dict(id=j,task=n,clock=t,method=a,step=step,pose=at,known=len(vis),
                   occurrences=len(items),distinct_choices=len(choices),actual_variants=len(issued),
                   choices=" ".join("%s/%s=%d"%(s,k,count) for (s,k),count in sorted(choices.items())),
                   stops=sum(row["position"]!="" for _,row,_ in items),
                   same_ask=sum(row["same_questions"] for _,row,_ in items),
                   min_change=min(durations),max_change=max(durations))


def verify(path,prefix):
    raw=lines(path)
    data=join(old_programs(plans()),raw)
    cell=list(population(data))
    values=list(total(cell))
    batch=list(status(raw))
    same=list(stable(data))
    for k,table in (("TASKS",cell),("TOTAL",values),("STOPS",batch),("VISIBLE",same)):
        save(prefix,k,table)
    print(digest(path),len(raw),"common",len(same),"unstable",sum(r["actual_variants"]>1 for r in same))
    for v in values:
        if v["clock"]=="all":
            print(v["method"],*(round(v[k],4) for k in ("capped","wait","calls","stops","thin")))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("prefix",type=Path)
    args=parser.parse_args()
    verify(args.path,args.prefix)
