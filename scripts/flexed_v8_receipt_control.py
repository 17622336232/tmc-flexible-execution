"""Reselection experiments on an executable event clock, never an online score.

The controller sees one normal offer and only the facts released so far.
The script enumerates every compatible pattern in a small, static domain.
A stored question and a concurrent transfer still use the same one slot.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from csv import DictWriter
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from research.flexed_v8.referee import read
from research.flexed_v8 import receipt_swap
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_ablation import run,masks
from scripts.flexed_v8_material_protocol import trial,files,history_path,WRITES

# Fixed before generating these cells. Do not count identical campus offers
# as independent deployments. Vary timer and ordering in both directions.
FAMILIES=(47,50,51,55,56,57)
PHASES=((2.6,.85),(4.75,1.65),(7.25,1.45))
MODES=("reference","exchange-only","retained-only","no-transfer","both",
       "no-P","no-G","no-delay","fixed","wait")


def flags(mode):
    if mode not in MODES:
        raise ValueError("Unknown diagnostic")
    return dict(exchange_at_receipt=mode not in ("reference","retained-only"),
                schedule_historical=mode not in ("reference","exchange-only"),
                transfer_setup=mode!="no-transfer")


def prior(n):
    cfg=trial(n)
    files(cfg)
    return dict(read(cfg["history"]),two_views=read(history_path(cfg)),one_image_transport=read(WRITES))


def checks(log):
    decisions=[r for r in log if r.get("stage")=="receipt-exchange"]
    switches=[r for r in decisions if r["selected"]=="here-first"]
    moves=[r for r in log if r["event"]=="advance"]
    remote={r["step"] for r in log if r.get("remote_origin")}
    forecast=realized=0
    for s in switches:
        if not s["proof"]["ok"] or s["risk_delta"]>0 or s["gain_s"]<=s["margin"]:
            raise ValueError("Bypass of the priced receipt gate")
        forecast+=int(s["credited_s"]>0.)
        matching=[r for r in moves if r["step"]==s["step"]+1 and r["site"]==s["due"]]
        realized+=int(bool(matching) and s["credited_s"]>0.)
    return dict(examined=len(decisions),reordered=len(switches),predicted=forecast,issued=realized,
                stored_jobs=len(remote),stored_motion=sum(r["step"] in remote for r in moves),
                vetoed_shape=sum(r["why"]=="different-camera-context" for r in decisions))


def calculate(n,bits,pair,forward,mode,history):
    t,u=pair
    more={}
    options=mode if mode in ("no-P","no-G","no-delay","fixed","wait") else "full"
    data=run(n,bits,t,options,history,extras=flags(mode),forward_follow=forward,upload=u,
             examine=lambda log:more.update(checks(log)))
    return dict(data,mode=mode,forward=forward,upload=u,**more)


def evaluate():
    for n in FAMILIES:
        history=prior(n)
        for pair,forward,bits,mode in product(PHASES,(False,True),masks(n),MODES):
            yield calculate(n,bits,pair,forward,mode,history)


def results(data):
    parts=defaultdict(list)
    keys=set()
    for row in data:
        group=(row["scope"],row["seconds"],row["upload"],row["forward"],row["mode"])
        key=(*group,row["case"])
        if key in keys or row["issued"]>row["predicted"] or row["predicted"]>row["reordered"]:
            raise ValueError("Repeated or inconsistent result")
        keys.add(key)
        parts[group].append(row)
    if len(parts)!=len(FAMILIES)*len(PHASES)*2*len(MODES):
        raise ValueError("Incomplete comparison")
    for n,(t,u),forward,mode in product(FAMILIES,PHASES,(False,True),MODES):
        values=parts[n,t,u,forward,mode]
        if {v["case"] for v in values}!={"".join(str(int(i)) for i in k) for k in masks(n)}:
            raise ValueError("Missing compatible case")
        yield dict(group=n,service=t,setup=u,forward=forward,mode=mode,n=len(values),
                   **{key:round(mean(v[key] for v in values),6)
                      for key in ("elapsed","wait","calls","shots","travel","cpu_ms","bound")},
                   **{key:sum(v[key] for v in values) for key in ("expired","W","P","G","held",
                      "examined","reordered","predicted","issued","stored_jobs","stored_motion","vetoed_shape")})


def report(data):
    for mode in MODES:
        a=[r for r in data if r["mode"]==mode]
        print(mode,len(a),*[round(mean(r[k] for r in a),3) for k in ("elapsed","wait","travel","cpu_ms")],
              *[sum(r[k] for r in a) for k in ("reordered","predicted","issued","stored_motion","expired")])
    def cells(mode):
        return {(row["scope"],row["seconds"],row["forward"],row["case"]):row["elapsed"] for row in data
                if row["mode"]==mode}
    before,after=cells("reference"),cells("both")
    if before.keys()!=after.keys():
        raise ValueError("Unmatched comparisons")
    d={k:before[k]-after[k] for k in after}
    print("Savings",mean(d.values()),min(d.values()),max(d.values()),
          Counter("better" if t>0 else "worse" if t<0 else "tie" for t in d.values()))


def sealed_prefix(n):
    """Stop as soon as the historical data cannot support the next request."""
    from scripts import flexed_v8_material_ablation as sim
    from scripts.flexed_v8_same_material import Recording,Measured,paired_execution,Unsupported
    cfg=trial(n)
    settings=sim.controls
    exchange=receipt_swap.exchange
    quotes=[]
    def deploy(config):
        p=settings(config)
        p["policy"].update(flags("both"))
        return p
    def inspect(*a,**kwargs):
        q=exchange(*a,**kwargs)
        quotes.append(q)
        return q
    try:
        clock=Measured(cfg)
        tape=Recording(n,"flexed",clock)
        with patch.object(sim,"controls",deploy),patch.object(receipt_swap,"exchange",inspect):
            result=paired_execution(n,prior(n),tape,"full")
        return dict(n=n,quotes=quotes,conditional=result)
    except Unsupported as err:
        return dict(n=n,quotes=quotes,gap=str(err))


def main():
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--table",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--prefix",action="store_true")
    args=p.parse_args()
    if args.prefix:
        write(args.file,[sealed_prefix(n) for n in (51,55,56,57)])
        return
    if args.read:
        data=read(args.file)
    else:
        data=list(evaluate())
        write(args.file,data)
    rows=list(results(data))
    report(data)
    if args.table:
        with args.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    main()
