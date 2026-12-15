"""Same authorizations and candidates with one different fixed tie order.

This is an internal mechanism control, not another online competitor.
The same issuer checks all hard constraints. No policy peeks at a result or
the actual residual service time. Only the stable enumeration order changes.
"""
from argparse import ArgumentParser
from csv import DictWriter
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from research.flexed_v8 import conditional_choice
from scripts.flexed_v8_implicit_follow import GROUPS,PHASES,prior,masks,run,switches,inspect
from scripts.flexed_v8_diagnostics import write
from research.flexed_v8.referee import read


def rank(p):
    # Released check in hand first, then the conditional return program.
    # Preserve the normal fixed ordering of all other feasible actions.
    return 0 if p.released_first else 1 if p.follow else 2


def alternative(n,bits,t,upload,h):
    original=conditional_choice.candidates
    def order(*a,**kw):
        candidates=original(*a,**kw)
        return tuple(sorted(candidates,key=rank))
    note={}
    with patch.object(conditional_choice,"candidates",order):
        v=run(n,bits,t,"fixed",h,extras=switches("fixed"),upload=upload,
              examine=lambda e:note.update(inspect(e)),omit_order=True)
        if upload==t and v["P"]+v["G"]:
            raise ValueError("No open service")
        return dict(v,mode="return-priority",setup=upload,**note)


def cells():
    for n in GROUPS:
        h=prior(n)
        for (t,u),bits in product(PHASES,masks(n)):
            yield alternative(n,bits,t,u,h)


def stats(rows,base):
    def collection(series,n,t,u,name):
        selected=[r for r in series if (r["scope"],r["seconds"],r["setup"],r["mode"])==(n,t,u,name)]
        m={r["case"]:r for r in selected}
        if len(selected)!=len(m) or set(m)!={"".join(str(int(x)) for x in b) for b in masks(n)}:
            raise ValueError("Unpaired opportunity")
        return m
    for n,(t,u) in product(GROUPS,PHASES):
        alt=collection(rows,n,t,u,"return-priority")
        full=collection(base,n,t,u,"full")
        local=collection(base,n,t,u,"fixed")
        d=[alt[k]["elapsed"]-full[k]["elapsed"] for k in alt]
        if any(alt[k]["calls"]!=full[k]["calls"] for k in alt):
            raise ValueError("Different reading count")
        yield dict(group=n,service=t,setup=u,n=len(d),
            full=round(mean(v["elapsed"] for v in full.values()),6),
            local=round(mean(v["elapsed"] for v in local.values()),6),
            return_priority=round(mean(v["elapsed"] for v in alt.values()),6),
            full_wait=round(mean(v["wait"] for v in full.values()),6),
            priority_wait=round(mean(v["wait"] for v in alt.values()),6),
            full_ms=round(mean(v["cpu_ms"] for v in full.values()),6),
            priority_ms=round(mean(v["cpu_ms"] for v in alt.values()),6),
            faster=sum(q>0 for q in d),slower=sum(q<0 for q in d),
            **{k:sum(r[k] for r in alt.values()) for k in ("expired","orders","known","P","G")})


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("base",type=Path)
    ap.add_argument("file",type=Path)
    ap.add_argument("--table",type=Path)
    ap.add_argument("--read",action="store_true")
    args=ap.parse_args()
    data=read(args.file) if args.read else list(cells())
    if not args.read:
        write(args.file,data)
    rows=list(stats(data,read(args.base)))
    print("All cases",len(data),mean(v["elapsed"] for v in data))
    for n in GROUPS:
        g=[r for r in rows if r["group"]==n]
        print(n,round(mean(r["return_priority"]-r["full"] for r in g),4),
              *[sum(r[k] for r in g) for k in ("faster","slower","orders","known","expired")])
    if args.table:
        with args.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
