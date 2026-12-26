"""Re-evaluate the *same* prefix experiment under independent physical clocks.

The decision program never receives a measured future execution. Only the
simulated platform uses the predeclared time grid and its direct-hop checks.
No new inference. Report both the action-only counterfactual and the
version that abstains in the absence of a supported readout.
"""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from itertools import product
import json
from math import ceil,isfinite
from pathlib import Path
from statistics import mean,median

from scripts.flexed_v8_component_clocks import ROOT,REG,load,digest,read
from scripts.flexed_v8_retained_control import (TASKS,clocks,one,masks,snapshots,archive,save_table)
from scripts.flexed_v8_width_distribution import (weight,observations,PREVIOUS,SOURCES,GROUPS)
from scripts.flexed_v8_ready_control import archive as scalar

SOURCE="76240234344895f1081a1ba8e0d9c60cf7e721fb13f652a115f87053d7ec0bc3"
SCOPES=("backfill","fresh","slow","first")
ARMS={
    "old":("old",{}),"retain":("retain",{}),"order":("order",{}),
    "without-P":("without-P",{}),"without-G":("without-G",{}),
    "wait":("old",dict(disable_material=True,disable_forward=True)),
    "supported-old":("old",dict(support_groups=True)),
    "supported":("order",dict(support_groups=True)),
    "joint":("order",dict(support_groups=True,prefix_history=True)),
    "eager":("order",dict(support_groups=True,always_required=True)),
}


def verified():
    if digest(REG)!=SOURCE:
        raise ValueError("Wrong calibration registration")
    completed=dict(load())
    if (read(ROOT/"summary.json")!=dict(registration=SOURCE,results=completed,calls=0)
            or len(completed)!=12 or any("failure" in row for row in completed.values())):
        raise ValueError("Calibration incomplete. All failures must be reported separately")
    return completed


def key(r):
    return r["scene"],r["kind"],r["source"],r["target"]


def independent(completed,only_first=False):
    by=defaultdict(lambda:defaultdict(list))
    routed=Counter()
    for name,record in completed.items():
        if record.get("calls")!=0:
            raise ValueError("Not a calibration")
        for t in record["intervals"]:
            if only_first and t["circuit"]!=1:
                continue
            edge=record["scene"],t["kind"],t["source"],t["target"]
            if not isfinite(t["seconds"]) or t["seconds"]<=0 or t["legs"]<1:
                raise ValueError("Invalid flight interval")
            by[edge][name].append(t["seconds"])
            routed[edge]+=int(t["legs"]>1)
    for edge,d in sorted(by.items()):
        # Four circuits of one world give only ONE layout observation.
        times=sorted(median(t) for t in d.values())
        yield dict(scene=edge[0],kind=edge[1],source=edge[2],target=edge[3],
                trips=sum(map(len,d.values())),layouts=len(d),indirect=routed[edge],
                median_s=round(median(times),8),high_s=round(times[ceil(.9*len(d))-1],8))


def overlaid(original,recent,mode):
    if mode not in SCOPES:
        raise ValueError("Unplanned timing alternative")
    source={key(v):v for v in original}
    new={key(v):v for v in recent}
    if len(source)!=len(original) or len(new)!=len(recent):
        raise ValueError("Conflicting calibration")
    for k,row in new.items():
        # Short-sample backfill leaves all previously measured
        # four-layout edges untouched, including their direct-map vetoes.
        if mode!="backfill" or k not in source or source[k]["layouts"]<4:
            source[k]=row
    return [v for k,v in sorted(source.items())]


def regimes(measured):
    original=list(archive())
    full=list(independent(measured))
    cold=list(independent(measured,True))
    if len(full)!=99 or any(v["layouts"]!=4 for v in full):
        raise ValueError("Incomplete directed timing panel")
    for name in SCOPES:
        recent=cold if name=="first" else full
        yield name,overlaid(original,recent,name),"high_s" if name=="slow" else "median_s"


def terminal_sensitivity(measured):
    """One terminal return per complete simulated flight, after all reads.

    Retain the hover in the main estimates. Dropping its layout from
    this edge only cannot move a paired difference by more than the
    absolute change of that one terminal edge. In particular this does
    not retrain the planner, change eligibility or select a faster trial.
    """
    edge=("campus","move","D3","H")
    other={name:r for name,r in measured.items() if name!="08-campus"}
    if len(measured)!=12 or len(other)!=11:
        raise ValueError("Wrong sensitivity panel")
    for label,clock,price in regimes(measured):
        selected=[v for v in clock if key(v)==edge]
        old,=selected
        change=[v for v in independent(other,label=="first") if key(v)==edge]
        new,=change
        if old["layouts"]!=(1 if label=="first" else 4) or new["layouts"]!=(1 if label=="first" else 3):
            raise ValueError("Unexpected terminal support")
        yield dict(mode=label,source=edge[2],target=edge[3],kept=old["layouts"],
                sensitivity=new["layouts"],full_s=old[price],omitted_s=new[price],
                max_pair_change_s=round(abs(old[price]-new[price]),8))


def records(measured):
    bank=dict(snapshots())["before-second"]
    camera=scalar()
    series=list(clocks())
    for label,platform,price in regimes(measured):
        for n,i,when,why in series:
            if when is None:
                continue
            for mask,arm in product(masks(n-7),ARMS):
                name,opt=ARMS[arm]
                fixed=camera if opt.get("support_groups") else None
                data=one(n,mask,when,name,bank,platform,constructed=False,
                         price=price,custom=opt,camera_bank=fixed)
                yield dict(mode=label,group=n,clock=i,mask="".join(str(int(b)) for b in mask),arm=arm,**data)
            print("checked",label,n,i,flush=True)


def checked(rows):
    lookup={(v["mode"],v["group"],v["clock"],v["mask"],v["arm"]):v for v in rows}
    expected={(t,n,i,"".join(str(int(b)) for b in mask),a)
              for n,i,when,why in clocks() if when
              for t,mask,a in product(SCOPES,masks(n-7),ARMS)}
    if len(lookup)!=len(rows) or set(lookup)!=expected:
        raise ValueError("Unmatched service or travel contrasts")
    causal(rows)
    for (t,n,i,b,a),v in lookup.items():
        twin=lookup[t,n,i,b[:3]+str(1-int(b[-1])),a]
        base=lookup[t,n,i,b,"old"]
        if (v["prefix"]!=twin["prefix"] or v["calls"]!=base["calls"] or v["evidence"]!=base["evidence"]
                or v["remote"]>v["chain"] or v["remote"] and b[-1]=="0"):
            raise ValueError("Future information, changed question, lost or unreleased evidence")
        if t!="first" and (v["sparse"] or v["fallback"]):
            raise ValueError("Missing a verified body clock")
        if a in ("joint","supported","eager") and v["remote"] and not (n==83 and b.count("1")==2):
            raise ValueError("Missing prior instrument support")
    return lookup


def causal(rows):
    """A future bit must not change the prefix at *any* receipt boundary."""
    reference={}
    for row in rows:
        if len(row["decisions"])!=4:
            raise ValueError("Incomplete temporal audit")
        for i,actions in enumerate(row["decisions"]):
            key=(row["mode"],row["group"],row["clock"],row["arm"],row["mask"][:i])
            if reference.setdefault(key,actions)!=actions:
                raise ValueError("Different pre-receipt actions at %s. Check timer cutoffs."%(key,))
    return len(reference)


def table(book,conditions):
    mixtures={k:weight(conditions,z) for k,z in (("prior",PREVIOUS),("seven-1",SOURCES),("seven-2",GROUPS))}
    for t,a in product(SCOPES,ARMS):
        ref="supported" if a in ("joint","eager") else "supported-old" if a.startswith("supported") else "old"
        pairs=[(v,book[t,n,i,m,ref]) for (mode,n,i,m,arm),v in book.items() if mode==t and arm==a]
        def equal(items):
            return [(v,b,1.) for v,b in items]
        views={"all":equal(pairs)}
        for k in ("none","one","many"):
            views[k]=equal([(v,b) for v,b in pairs if ("none","one","many")[min(2,v["mask"].count("1"))]==k])
        for n in TASKS:
            views[str(n)]=equal([(v,b) for v,b in pairs if v["group"]==n])
        for label,w in mixtures.items():
            part=[]
            for n in TASKS:
                for mask in w[n]:
                    sample=[(v,b) for v,b in pairs if v["group"]==n and v["mask"]==mask]
                    if not sample:
                        raise ValueError("Do not impute missing panel")
                    part.extend((v,b,1./len(w[n])/len(sample)) for v,b in sample)
            views[label]=part
        for k,values in views.items():
            norm=sum(w for v,b,w in values)
            avg=lambda f:round(sum(f(v,b)*w for v,b,w in values)/norm,6)
            delta=lambda v,b:b["elapsed"]-v["elapsed"]
            yield dict(mode=t,view=k,arm=a,reference=ref,support_rows=len(values),
                elapsed_s=avg(lambda v,b:v["elapsed"]),with_cost_s=avg(lambda v,b:v["elapsed"]+.001*v["cpu_ms"]),
                gain_s=avg(delta),gain_with_cost_s=avg(lambda v,b:delta(v,b)+.001*(b["cpu_ms"]-v["cpu_ms"])),
                wait_s=avg(lambda v,b:v["wait"]),travel_s=avg(lambda v,b:v["travel"]),
                shutters=avg(lambda v,b:v["shots"]),calls=avg(lambda v,b:v["calls"]),
                adoption=avg(lambda v,b:v["remote"]),double=avg(lambda v,b:v["chain"]),
                profile_moves=avg(lambda v,b:v["joint_prefix"]),
                abstained=avg(lambda v,b:v["unsupported"]>0),
                faster=avg(lambda v,b:delta(v,b)>.0001),slower=avg(lambda v,b:delta(v,b)<-.0001),
                worst_s=round(max(0.,-min(delta(v,b) for v,b,w in values)),6),
                denial=avg(lambda v,b:v["denied"]>0),routed=avg(lambda v,b:v["routed"]>0),
                thin=avg(lambda v,b:v["sparse"]+b["sparse"]>0),missing=avg(lambda v,b:v["fallback"]+b["fallback"]>0),
                overrun=avg(lambda v,b:v["expired"]>0))


def main():
    p=ArgumentParser()
    p.add_argument("tape",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--clocks",type=Path)
    p.add_argument("--terminal-check",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    measured=verified()
    if args.terminal_check:
        save_table(args.terminal_check,list(terminal_sensitivity(measured)))
    if args.clocks:
        save_table(args.clocks,[dict(period="first" if k else "all",**v)
                   for k in (False,True) for v in independent(measured,k)])
    if not args.read:
        with args.tape.open("x",encoding="utf-8") as f:
            for row in records(measured):
                print(json.dumps(row,allow_nan=False),file=f)
    book=checked([json.loads(l) for l in args.tape.read_text().splitlines()])
    report=list(table(book,list(observations())))
    save_table(args.table,report)
    for r in report:
        if r["arm"] in ("order","supported","joint") and r["view"] in ("all","prior","seven-2"):
            print(*(r[k] for k in ("mode","view","arm","gain_s","faster","slower","adoption","missing")))


if __name__=="__main__":
    main()
