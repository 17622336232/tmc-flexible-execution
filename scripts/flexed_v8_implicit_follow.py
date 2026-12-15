"""Controlled no-preference offers. Every phase and pattern is retained."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictWriter
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_ablation import run, masks
from scripts.flexed_v8_material_protocol import RECEIPT_GROUPS
from scripts.flexed_v8_receipt_control import checks, flags, prior, read

GROUPS=(*RECEIPT_GROUPS,56)
PHASES=((3.4,.95),(5.6,1.55),(9.25,2.3),(5.,5.))
MODES=("original-order","receipts","return","reopen","full",
       "no-P","no-G","no-delay","fixed","wait")


def switches(mode):
    if mode not in MODES:
        raise ValueError("Unknown control")
    return dict(flags("reference" if mode=="original-order" else "both"),
                return_sweep=mode not in ("original-order","receipts"),
                reopen_local=mode not in ("original-order","receipts","return"),
                serve_known=mode not in ("original-order","receipts","return","reopen"))


def inspect(log):
    values=checks(log)
    q=[v for v in log if v["event"]=="selection" and v.get("stage") in ("pending","after-shutter")]
    launches=[v for v in log if v["event"]=="advance"]
    if any(v["event"]=="authorized-prefix" and
           (v["supplied_secondary"]!=0 or v["read_preference"]!="omitted") for v in log):
        raise ValueError("Fabricated scheduling preference")
    values.update(orders=sum(v["selected"].endswith("-return") for v in launches),
                  known=sum(v["selected"].endswith("-known") for v in launches),
                  unchanged=sum(v["selected"]=="W" and v["alternatives"]!=[] for v in q))
    return values


def cells():
    for n in GROUPS:
        history=prior(n)
        for (t,up),bits,mode in product(PHASES,masks(n),MODES):
            options=mode if mode in ("no-P","no-G","no-delay","fixed","wait") else "full"
            extra={}
            v=run(n,bits,t,options,history,extras=switches(mode),upload=up,
                  examine=lambda log:extra.update(inspect(log)),omit_order=True)
            yield dict(v,mode=mode,setup=up,**extra)


def tables(rows):
    by=defaultdict(list)
    for v in rows:
        if (v["seconds"]==v["setup"] and (v["P"] or v["G"])
                or v["mode"] in ("no-P","wait") and v["P"]
                or v["mode"] in ("no-G","wait") and v["G"]
                or v["scope"]==56 and v["P"]):
            raise ValueError("Unpermitted launch")
        by[v["scope"],v["seconds"],v["setup"],v["mode"]].append(v)
    if len(by)!=len(GROUPS)*len(PHASES)*len(MODES):
        raise ValueError("Unequal conditions")
    for n,(t,u),m in product(GROUPS,PHASES,MODES):
        expected={"".join(str(int(b)) for b in k) for k in masks(n)}
        a=by[n,t,u,m]
        if set(r["case"] for r in a)!=expected or len(a)!=len(expected):
            raise ValueError("Missing or repeated branch")
        yield dict(group=n,service=t,setup=u,mode=m,n=len(a),
                   **{k:round(mean(v[k] for v in a),6) for k in
                      ("elapsed","wait","calls","shots","travel","bound","cpu_ms")},
                   **{k:sum(v[k] for v in a) for k in
                      ("W","P","G","delayed","held","unused","expired","examined","reordered",
                       "stored_motion","orders","known","unchanged")})


def summary(rows):
    def index(name):
        return {(r["scope"],r["case"],r["seconds"]):r for r in rows if r["mode"]==name}
    full=index("full")
    for name in MODES:
        other=index(name)
        if set(other)!=set(full):
            raise ValueError("Unpaired")
        delta=[other[k]["elapsed"]-full[k]["elapsed"] for k in full]
        print(name,len(other),*[round(mean(r[k] for r in other.values()),4) for k in ("elapsed","wait","cpu_ms")],
              sum(r["expired"] for r in other.values()),round(mean(delta),3),
              Counter("better" if t>0 else "worse" if t<0 else "equal" for t in delta))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--table",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    data=read(args.file) if args.read else list(cells())
    if not args.read:
        write(args.file,data)
    public=list(tables(data))
    summary(data)
    if args.table:
        with args.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(public[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(public)
