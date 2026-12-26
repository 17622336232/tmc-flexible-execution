"""Causal timing and exposure comparison at the first full survey.

No oracle in the controller. The design weights and possible placements
are applied by the scorer after the controls have run. The initial joint
question is forced in the site controls. The unmodified delegation has
its own separate record, which never borrows a forced result.
"""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_live_slots import (GROUPS,OPTIONAL,PHASES,DEPLOY,
      snapshots,sources,mission,augmented)
from scripts.flexed_v8_design_support import design,save
from research.flexed_v8.referee import lines

ARMS=("local","broad","wait","D4","D3","D2","D1")


def common():
    # Pre-decision developer offers including one early-stop task.
    # All three catalogues are inspected for *decisions* only. The last
    # also includes this cohort, so never apply it as if prospective.
    clocks=augmented()
    for tag,bank in snapshots():
        for n in GROUPS:
            src=sources(n,bank,clocks)
            for pricing in ("old","exact","guarded"):
                v=mission(*src,"0001","ordinary",flags=dict(DEPLOY,count_matched_tail=pricing!="old",
                                             worst_tail_fallback=pricing=="guarded"))
                r=v["first"]
                yield dict(task=n,stage=tag,count_matched=pricing,width=v["width"],reason=r["why"],
                          before_s=r["old_s"],aligned_s=r["new_s"],fallback=r["fallback"],applied=r["changed"])


def study():
    clocks=augmented()
    bank=next(iter(snapshots()))[1]
    scenarios=design()
    for n in OPTIONAL:
        src=sources(n,bank,clocks)
        for i,(mask,p) in enumerate(product(sorted(set(scenarios[n])),PHASES)):
            for j in range(len(ARMS)):
                arm=ARMS[(i+j)%len(ARMS)]
                flags=dict(row_material=arm!="local",staged_quotes=True)
                target=None if arm in ("local","broad") else "" if arm=="wait" else arm
                r=mission(*src,mask,p,flags=flags,impose=True,intervene=target)
                yield dict(group=n,arm=arm,**r)
        print("finished",n,flush=True)


def validate(rows,pop):
    data={(r["group"],r["mask"],r["phase"],r["arm"]):r for r in rows}
    required={(n,m,p,a) for n in OPTIONAL for m,p,a in product(set(pop[n]),PHASES,ARMS)}
    if set(data)!=required or len(rows)!=len(data):
        raise ValueError("Inconsistent schedule or duplicated controls")
    for k in {i[:3] for i in data}:
        ref=data[k+("local",)]
        for a in ARMS:
            v=data[k+(a,)]
            if (not v["complete"] or v["missing"] or v["thin"] or v["width"]!=4
                 or v["fields"]!=4+k[1].count("1") or v["calls"]!=ref["calls"] or
                 v["widths"]!=ref["widths"] or set(v["release"].split())!=set(ref["release"].split())
                 or v["legs"][-1]!="H" or (k[2]=="no-window" and (v["P"] or v["G"]))):
                raise ValueError("Changed service shape, rights or incomplete timing")
    return data


def table(rows):
    pop=design()
    data=validate(rows,pop)
    for n in OPTIONAL:
        for phase in ("all",*PHASES):
            positions=[(n,m,p) for m in pop[n] for p in PHASES if phase in ("all",p)]
            def avg(fn):
                return mean(fn(k) for k in positions)
            def lookup(k,arm):
                return data[k+(arm,)]
            choices=[a for a in ARMS[2:] if a=="wait" or any(lookup(k,a)["action"]==a for k in positions)]
            for a in ARMS:
                use=lambda k:lookup(k,a)
                yield dict(task=n,phase=phase,arm=a,cells=len(set(positions)),seconds=avg(lambda k:use(k)["elapsed"]),
                     wait=avg(lambda k:use(k)["wait"]),travel=avg(lambda k:use(k)["travel"]),
                     cpu_ms=avg(lambda k:use(k)["cpu_ms"]),calls=avg(lambda k:use(k)["calls"]),
                     local_gain=avg(lambda k:lookup(k,"local")["elapsed"]-use(k)["elapsed"]),
                     vs_wait=avg(lambda k:lookup(k,"wait")["elapsed"]-use(k)["elapsed"]),
                     vs_last=avg(lambda k:lookup(k,"D4")["elapsed"]-use(k)["elapsed"]),
                     launched=avg(lambda k:use(k)["action"]!="wait"),
                     other=avg(lambda k:use(k)["action"] not in ("D4","wait")),
                     timely=avg(lambda k:use(k)["timely"]),
                     expired=sum(use(k)["clipped"] for k in set(positions)),
                     unique_choices=len(set(use(k)["action"] for k in positions)),
                     oracle_room=avg(lambda k:use(k)["elapsed"]-min(lookup(k,q)["elapsed"] for q in choices)))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("history","study","verify"))
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    if args.mode=="history":
        save(args.prefix,"PRICE",common())
    else:
        raw=args.prefix.with_suffix(".jsonl")
        if args.mode=="study":
            with raw.open("x") as f:
                for row in study():
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
        effects=list(table(lines(raw)))
        save(args.prefix,"SITES",effects)
        for r in effects:
            if r["phase"]=="all" and r["arm"] in ("local","broad"):
                print(r)
