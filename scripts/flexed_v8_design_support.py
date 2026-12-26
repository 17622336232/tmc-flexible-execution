"""Post-run weighting, strictly separate from the robot's inputs.

Integrate the *public simulator design* over its whole space. Never read
a particular scene, seed, answer or hidden file. Complete only missing
controlled cells before comparing the target design. No method is told
the frequencies, the number of positives or their locations.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
import json
from statistics import mean

from research.flexed_v8.history import digest
from scripts.flexed_v8_split_control import references
from scripts.flexed_v8_conditioned_programs import (
    GROUPS,PROGRAMS,PHASES,controls_grid,checked,compare)
from scripts.flexed_v8_window_clocks import platform
from scripts.flexed_v8_width_distribution import observations
from scripts.flexed_v8_context_measure import save


SCENE="50ebc9cacd299bb2d4b3f65565193e74a62ac1ff12cc537b7a8373c187514a85"


def population(n):
    if n in (81,83,87):
        for counts in product((1,2,3,4),repeat=4):
            if n==83:
                bits=[x<3 for x in counts]
            else:
                extreme=(max if n==81 else min)(counts)
                bits=[x==extreme for x in counts]
            yield "".join(str(int(v)) for v in bits)
    elif n in (82,86):
        # Both initial approaches have a vehicle. Each of the remaining
        # two requires that both independent obstructions be absent.
        for box3,car3,box4,car4 in product((0,1),repeat=4):
            yield "00"+str(int(not(box3 or car3)))+str(int(not(box4 or car4)))
    elif n in (84,85):
        for i in range(4):
            yield "0"*i+"1"+"0"*(3-i)
    else:
        raise ValueError("Unknown four-site task")


def design():
    if digest(Path("experiments/task_attack/scene.py"))!=SCENE:
        raise ValueError("The design has changed")
    return {k:list(population(k)) for k in GROUPS}


def cover(mix):
    layouts=list(observations())
    for task,space in mix.items():
        empirical=[m for i,n,m,_ in layouts if n==task]
        if any(v is None for v in empirical):
            raise ValueError("An unknown response is not a negative")
        for name,items in (("design",space),("observed",empirical)):
            amounts=Counter(v.count("1") for v in items)
            yield dict(task=task,origin=name,combinations=len(items),distinct=len(set(items)),
                    none=amounts[0]/len(items),one=amounts[1]/len(items),
                    many=1-(amounts[0]+amounts[1])/len(items),mean=mean(v.count("1") for v in items))


def support(mix,previous):
    return {n:sorted(set(mix[n])-set(previous[n])) for n in GROUPS}


def both(src):
    released,combinations,original=references()
    more=support(design(),combinations)
    extra=checked([json.loads(l) for l in src.read_text().splitlines()],more)
    if any(r.get("missing") or r.get("thin") for r in extra.values()):
        raise ValueError("A simulated clock lacks physical support")
    if set(original)&set(extra):
        raise ValueError("Repeated historical cells")
    return {**original,**extra}


def per_tier(book,mix):
    """Every family gets one vote. Preserve zero-, single- and multi-review effects."""
    for n in GROUPS:
        for label,select in (("none",lambda k:k==0),("one",lambda k:k==1),("several",lambda k:k>1)):
            masks=[v for v in mix[n] if select(v.count("1"))]
            if not masks:
                continue
            for arm in PROGRAMS:
                def avg(attr):
                    return mean(attr(book[n,m,p,arm]) for m,p in product(masks,PHASES))
                yield dict(task=n,tier=label,weight=len(masks)/len(mix[n]),arm=arm,
                        seconds=avg(lambda v:v["elapsed"]+v.get("cpu_ms",0.)*.001),
                        calls=avg(lambda v:v["calls"]),waiting=avg(lambda v:v["wait"]),
                        travel=avg(lambda v:v["travel"]),first_width=avg(lambda v:v["first_width"]))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("new",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--earlier",type=Path,help="Keep all complete panels from the first timing bank")
    args=p.parse_args()
    mix=design()
    if not args.read:
        _,available,_=references()
        miss=support(mix,available)
        print("new controlled branches",{n:len(m) for n,m in miss.items()},flush=True)
        kept=[]
        if args.earlier:
            previous=[json.loads(line) for line in args.earlier.read_text().splitlines()]
            seen=checked(previous,miss)
            redo={(n,m) for (n,m,p,arm),r in seen.items() if r["thin"] or r["missing"]}
            kept=[v for v in previous if (v["group"],v["mask"]) not in redo]
            miss={k:[m for m in ls if (k,m) in redo] for k,ls in miss.items()}
            print("retained",len(kept),"recompute all arms on unsupported branches",sorted(redo))
        with args.new.open("x",encoding="utf-8") as f:
            for v in kept:
                print(json.dumps(v,allow_nan=False),file=f)
            for v in controls_grid(platform(),miss):
                print(json.dumps(v,allow_nan=False),file=f,flush=True)
    book=both(args.new)
    durations=list(compare(book,{"design":mix}))
    save(args.prefix,"SUPPORT",cover(mix))
    save(args.prefix,"TIERS",per_tier(book,mix))
    save(args.prefix,"PROGRAMS",durations)
    for r in durations:
        if r["task"]=="all":
            print(r["arm"],r["seconds"],r["gain_vs_tree_s"],r["gain_vs_script_s"])
