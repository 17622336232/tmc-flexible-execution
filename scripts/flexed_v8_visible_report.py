"""Compare matched legal reactive controls to the sealed history-based policy."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from pathlib import Path
from scripts import flexed_v8_visible_wait as trial
from scripts import flexed_v8_offline_panel as costs
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_slot_series import identity,sealed,lines


def evidence():
    rows,wall=sealed(trial.OUTPUT,list(trial.jobs()),trial.signature())
    names=("flexed",*trial.NAMES)
    original=[r for r in lines(trial.role.TARGET) if r["arm"]=="shape-80"]
    items=defaultdict(dict)
    decisions=defaultdict(set)
    sizes=Counter()
    limits=Counter()
    reasons=Counter()
    for r in rows+original:
        m="flexed" if r["arm"]=="shape-80" else r["arm"]
        key=identity(r)[:-1]
        if m in items[key] or r["actual_requests"] or r["input_history"]!=trial.prepare().observed:
            raise ValueError("Unmatched or leaking program")
        items[key][m]=r
        if not r["complete"]:
            continue
        issued(r)
        if not trial.measured.same(r):
            raise ValueError("Clock mismatch")
        for decision in r.get("observed_checks",()):
            k=r["task"],m,decision["state"]
            if decision["selected"]!="W" and not decision["joint"]:
                raise ValueError("No certificate")
            reasons[r["task"],m,decision["cause"]]+=1
            if decision["cause"]=="calculation-limit":
                limits[k]+=1
            else:
                sizes[k]+=1
                decisions[k].add((decision["selected"],decision["target"]))
    if len(items)!=490 or any(set(v)!=set(names) for v in items.values()):
        raise ValueError("Lost task")
    aligned=[]
    for key,anon in zip(sorted(items),costs.read_panel()):
        cell=items[key]
        b=cell["flexed"]
        if b["elapsed"]!=anon["flexed_cost"] or key[0]!=anon["task"]:
            raise ValueError("Position mismatch")
        record=dict(anon)
        for m in names:
            r=cell[m]
            record[m]=r
        aligned.append(record)
    tallies=[]
    audit=[]
    for task in (0,*costs.TASKS):
        group=[r for r in aligned if task in (0,r["task"])]
        for m in names:
            runs=[r[m] for r in group]
            def cap(r):
                return r["elapsed"] if r["complete"] else costs.K
            def metric(k):
                if all(k in r for r in runs):
                    return costs.weighted(group,lambda x:x[m][k])
            duration=costs.weighted(group,lambda x:cap(x[m]))
            same=sum(x[m]["complete"] and x[m]["observed"][0]==x["flexed"]["observed"][0]
                     and x[m]["initial"].get("return_order")==x["flexed"]["initial"].get("return_order")
                     for x in group)
            tallies.append(dict(task=task,arm=m,rows=len(group),complete=sum(r["complete"] for r in runs),
                 same_opening=same,total_s=duration,wait=metric("wait"),calls=metric("calls"),
                 flight=metric("travel"),shots=metric("shots"),impact_vs_history_s=duration-costs.metric(group,"flexed"),
                 slower_than_return_sr_s=duration-costs.metric(group,"return_sr"),
                 CPU_ms=metric("cpu_ms"),forward=metric("G"),advance_photo=metric("P"),used=metric("used"),
                 timely=metric("timely"),limits=sum(r.get("limited",0) for r in runs)))
            if m=="flexed":
                continue
            keys={k for k in set(sizes)|set(limits) if k[1]==m and task in (0,k[0])}
            audit.append(dict(task=task,arm=m,states=len(keys),decisions=sum(sizes[k]+limits[k] for k in keys),
                        repeated=sum(sizes[k]>=2 for k in keys),vary=sum(len(decisions[k])>1 for k in keys),
                        deadline=sum(limits[k] for k in keys),
                        applicable=sum(v for (n,a,why),v in reasons.items()
                                       if task in (0,n) and a==m and why=="fixed-pending")))
    # Costs are evaluator-only. No masks, photos, answers or branch labels.
    paired=[]
    for r in aligned:
        e={k:r[k] for k in ("task","case","clock")}
        for m in trial.NAMES:
            v=r[m]
            e[m+"_cost"]=v["elapsed"] if v["complete"] else costs.K
            e[m+"_success"]=int(v["complete"])
        paired.append(e)
    return dict(RESULTS=tallies,AUDIT=audit,TIME=wall,PAIRED=paired)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--paired-only",type=Path)
    args=p.parse_args()
    output=args.out
    tables=evidence()
    if args.paired_only:
        costs.write(args.paired_only,tables["PAIRED"],list(tables["PAIRED"][0]))
    if output:
        for k,v in tables.items():
            trial.train.save(output,k,v)
    print(*tables["RESULTS"][:3],*tables["AUDIT"][:2],sep="\n")
