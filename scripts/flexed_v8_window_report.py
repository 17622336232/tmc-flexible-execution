"""Evaluate information opportunity cost on the full paired event grid."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict,Counter
from scripts import flexed_v8_window_lab as run
from scripts import flexed_v8_compression_report as tested
from scripts.flexed_v8_slot_controls import lab,previous,joined
from scripts.flexed_v8_chronology import save
from scripts.flexed_v8_slot_series import identity


def changes(r,former):
    impact=Counter()
    for row in r:
        key=identity(row)[:-1]
        old=former[key+("responsive",)]
        fixed=former[key+("frozen",)]
        if not joined(old):
            label="formerly-kept"
        elif old["elapsed"]<fixed["elapsed"]:
            label="formerly-faster"
        else:
            label="formerly-slower"
        impact[row["arm"],label,bool(joined(row))]+=1
    return [dict(treatment=m,observed=tag,join=j,positions=n)for (m,tag,j),n in sorted(impact.items())]


def audit(rows):
    seen=defaultdict(set)
    limited=Counter()
    for v in rows:
        if not v["complete"]:
            continue
        tested.verified(v)
        for q in v["quotes"]:
            for tag in q["excluded"].values():
                limited[v["task"],v["arm"],tag]+=1
            if q["reason"]=="calculation-limit":
                limited[v["task"],v["arm"],"overall-limit"]+=1
        if v["quotes"] and v["quotes"][0]["step"]==2:
            q=v["quotes"][0]
            if q["known"]:
                raise ValueError("Observed a pending answer")
            # Only an actually transmitted request with a visible write
            # can appear here. No future duration or answer in this key.
            key=v["task"],v["arm"],tuple(q["sites"]),round(q["setup_s"],6)
            if not q["window"]:
                seen[key].add(q["selected"])
    if not seen:
        raise ValueError("No observed treatments")
    return [dict(task=n,arm=m,sites=" ".join(q),setup_s=s,actions=" ".join(sorted(values)),
                 distinct=len(values))for (n,m,q,s),values in sorted(seen.items())]


def report(path,out):
    records,times=lab.series.sealed(path,list(run.tasks()),run.signature())
    old=previous()
    checks=audit(records)
    peer=tested.sources(path.parent)
    reference=[v for v in old.values() if v["arm"]=="responsive"]
    group=[dict(v,arm="flexed") if v["arm"]=="conditional" else v for v in records]
    rows=tested.compute(group+peer+reference,methods=("flexed","maximum","responsive","prior","srdrone","typefly"))
    shift=changes(records,old)
    for r in shift:
        print(r)
    for r in rows:
        if r["task"]==0 and r["clock"]=="all" and r["study"] in ("location","fixed"):
            print(r["study"],r["arm"],round(r["total_s"],3),r["joined"],r["cost_capped"])
    print("mixed decisions",sum(v["distinct"]>1 for v in checks),"limited",
          sum(bool(v["limited"]) for v in records),"clipped",sum(bool(v.get("clipped")) for v in records))
    save(out,"PERFORMANCE",rows)
    save(out,"WALL",times)
    save(out,"REVISIONS",shift)
    save(out,"CHECKS",checks)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report(args.path,args.out)
