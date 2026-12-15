"""Separate prediction quality from its effect on complete schedules."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from statistics import mean,median
from pathlib import Path
from csv import DictWriter

from research.flexed_v8.referee import read
from scripts.flexed_v8_history_refresh import SOURCE,PRIOR,block
from scripts.flexed_v8_implicit_follow import PHASES,GROUPS,masks,run,prior,switches,inspect
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_protocol import trial

MODES=("previous","timing","uniform-layout","recalibrated")


def traces():
    data=read(SOURCE)
    cut={block(n) for n in PRIOR}
    for n in GROUPS:
        before=prior(n)
        for (t,u),bits in product(PHASES,masks(n)):
            for name in MODES:
                h=dict(before)
                if name!="previous":
                    h["role_legs"]=[row for row in data["legs"] if row["block"] in cut]
                if name=="recalibrated":
                    # A separate rolling-data sensitivity. No service clock
                    # of a new response enters the scripted return tape.
                    key="equipment" if trial(n)["transfer"]["scene"]=="equipment" else "other"
                    h["two_views"]=data[key]
                choose=dict(switches("full"),balance_layouts=name in ("uniform-layout","recalibrated"))
                notes={}
                item=run(n,bits,t,"full",h,extras=choose,upload=u,
                         examine=lambda e:notes.update(inspect(e)),omit_order=True)
                if t==u and (item["P"] or item["G"]):
                    raise ValueError("Unsubmitted action")
                yield dict(item,setup=u,method=name,**notes)


def evaluate(data):
    for n,(t,u) in product(GROUPS,PHASES):
        choices={}
        for name in MODES:
            rows=[x for x in data if (x["scope"],x["seconds"],x["setup"],x["method"])==(n,t,u,name)]
            current={x["case"]:x for x in rows}
            cases={"".join(str(int(x)) for x in mask) for mask in masks(n)}
            if len(rows)!=len(current) or set(current)!=cases:
                raise ValueError("Unpaired contrast")
            choices[name]=current
            base=choices["previous"]
            if any(base[c]["calls"]!=current[c]["calls"] for c in cases):
                raise ValueError("Changed obligations")
            delta=[base[c]["elapsed"]-current[c]["elapsed"] for c in cases]
            yield dict(group=n,seconds=t,setup=u,method=name,n=len(rows),
                       **{k:round(mean(v[k] for v in rows),7) for k in ("elapsed","travel","wait","calls","cpu_ms")},
                       **{k:sum(v[k] for v in rows) for k in ("P","G","unchanged","expired","held","unused")},
                       faster=sum(x>0 for x in delta),slower=sum(x<0 for x in delta))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--table",type=Path)
    parser.add_argument("--read",action="store_true")
    args=parser.parse_args()
    data=read(args.path) if args.read else list(traces())
    if not args.read:
        write(args.path,data)
    records=list(evaluate(data))
    for name in MODES:
        a=[v for v in data if v["method"]==name]
        b=[v for v in records if v["method"]==name]
        print(name,len(a),*[round(mean(x[k] for x in a),5) for k in ("elapsed","wait","travel","cpu_ms")],
              *[sum(x[k] for x in b) for k in ("P","G","unchanged","expired","faster","slower")])
    if args.table:
        with args.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(records)
