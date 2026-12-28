"""Reconcile original, last-question removal, and interleaved timing stress."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from statistics import mean
from pathlib import Path
from scripts import flexed_v8_slot_controls as c
from scripts.flexed_v8_slot_report import as_transfer,validate
from scripts.flexed_v8_compression_report import verified
from scripts.flexed_v8_chronology import save


def decision(v):
    return next((r["selected"] for r in v["decisions_live"] if r["step"]==2),"none")


def branches(rows):
    grouped=defaultdict(list)
    for v in rows:
        if v["arm"] in c.lab.MODES:
            grouped[v["task"],v["arm"],v["phase"]].append(v)
    for key,group in sorted(grouped.items()):
        paths=Counter(decision(v) for v in group)
        good=Counter(decision(v) for v in group if not v["clipped"])
        if len(paths)>1:
            yield dict(task=key[0],mode=key[1],phase=key[2],cases=len(group),
                       actions=str(dict(paths)),nonlimit=str(dict(good)),nonlimit_different=len(good)>1,
                       max_ms=max(v["peak_ms"] for v in group))


def approach(v):
    return any("S4" in d["group"] and d["selected"]!="W" for d in v["decisions_live"])


def prefix(v):
    pos=next(i for i,g in enumerate(v["observed"]) if "S4"in g)
    actual=tuple((d["step"],d["selected"],d["at"]) for d in v["decisions_live"] if d["step"]-2<pos)
    return (v["observed"][:pos+1],actual)


def explain(original,current):
    grouped=defaultdict(list)
    for key,a in current.items():
        if key[-1]!="responsive":
            continue
        peer=key[:-1]+("frozen",)
        b=current[peer]
        prior,ref=original[key],original[peer]
        ok=a["complete"] and b["complete"]
        if ok:
            for m in (a,b):
                if approach(m):
                    raise ValueError("Final primary advance was not held")
                verified(m)
        earlier=prior["elapsed"]-ref["elapsed"]
        same=ok and prefix(a)==prefix(prior) and prefix(b)==prefix(ref)
        change=a["elapsed"]-b["elapsed"] if ok else None
        grouped[approach(ref),earlier>0].append((same,earlier,change))
    for key,items in sorted(grouped.items()):
        good=[(e,h) for same,e,h in items if same]
        yield dict(last_in_prior=key[0],lost=key[1],pairs=len(items),
               incomplete=sum(h is None for same,e,h in items),
               changed_prefix=sum(not same and h is not None for same,e,h in items),
               equivalent=len(good),still_slower=sum(h>0 for e,h in good),
               first_gap=mean(e for e,h in good) if good else None,
               held_gap=mean(h for e,h in good) if good else None)


def restore(old,new):
    grouped=defaultdict(list)
    for k,v in old.items():
        if k[-1] in c.probe.METHODS and k[3].startswith("timed-"):
            varied=k in new
            result=new.get(k,v)
            if varied!=as_transfer(v["observed"]):
                raise ValueError("Nonuniform interleaved treatment")
            if result["complete"] and result["observed"]!=v["observed"]:
                raise ValueError("Different observation path")
            grouped[k[3],k[-1]].append((v,result,varied))
    for (clock,arm),values in sorted(grouped.items()):
        cost=lambda r:r["elapsed"] if r["complete"] else 720.
        yield dict(clock=clock,arm=arm,programs=len(values),changed=sum(flag for _,_,flag in values),
             uniform_mean_s=mean(cost(a)for a,b,z in values),restored_mean_s=mean(cost(b)for a,b,z in values),
             incomplete=sum(not b["complete"]for a,b,z in values))


def report(path,out):
    data,times=c.sealed(path,list(c.tasks()),c.signature())
    current={c.identity(r):r for r in data}
    old=c.previous()
    findings=dict(DIVERGENCE=list(branches(old.values())),COST=list(explain(old,current)),
                  SUBSTITUTION=list(restore(old,current)),WALL=times)
    for name,rows in findings.items():
        for v in rows:
            if name=="COST" or v.get("changed",0):
                print(v)
        save(out,name,rows)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    o=p.parse_args()
    report(o.path,o.out)
