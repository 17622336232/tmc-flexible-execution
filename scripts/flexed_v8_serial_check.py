"""Recompute only the two serial-order arms affected by a coupled toggle.

Maintain the original table. At the one serial entry gate permit a checked
reorder, leaving overlap credit at zero. Do not activate geometry exchange.
"""
from argparse import ArgumentParser
from itertools import chain
import json
from pathlib import Path
from unittest.mock import patch
from research.flexed_v8.receipt_swap import order_released
from scripts import flexed_v8_component_effects as slots
from scripts import flexed_v8_survey_attribution as shelves
from scripts.flexed_v8_design_support import design,both,save

SERIAL=(4,5)


def independent(plan,facts,later,frame,schema,costs,opt,**kwargs):
    if not opt["disable_forward"] or not opt["schedule_released"]:
        raise ValueError("Only the isolated serial treatment is eligible")
    result=order_released(plan,facts,later,frame,schema,costs,
                          dict(opt,independent_serial_order=True),**kwargs)
    if result.get("debited_s",0.)!=0:
        raise ValueError("Movement disabled, so no overlap credit")
    return result


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def substitute(old,new):
    def key(r):
        return (r["group"],r.get("tape"),r["phase"],r["mask"],r["arm"])
    def index(rows):
        found={key(r):r for r in rows}
        if len(found)!=len(rows):
            raise ValueError("Repeated cell")
        return found
    a=index(old)
    b=index(new)
    if set(b)!={k for k in a if k[-1] in SERIAL}:
        raise ValueError("Missing or extra counterfactual")
    if any(v["G"] or not v["complete"] or v["first_width"]!=4 or v.get("expired") for v in new):
        raise ValueError("The isolation control did not stay serial")
    changes=[k for k,r in b.items() if r["legs"]!=a[k]["legs"] or r["order"]!=a[k]["order"]
             or abs(r["elapsed"]-a[k]["elapsed"])>.00001]
    return list({**a,**b}.values()),changes


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("raw_dir",type=Path)
    p.add_argument("version")
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    root=args.raw_dir
    out=root/args.version
    mix=design()
    old=lines(root/"warehouse01.jsonl")+lines(root/"factors01.jsonl")
    filename=out.with_suffix(".jsonl")
    if not args.read:
        with filename.open("x",encoding="utf-8") as f,patch(
                "research.flexed_v8.receipt_swap.order_released",independent):
            for row in chain(shelves.run(mix,SERIAL),slots.run(SERIAL)):
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
    new=lines(filename)
    all_rows,changes=substitute(old,new)
    matched=[v for v in all_rows if v.get("tape")]
    subset=[v for v in all_rows if not v.get("tape")]
    ref=both(root/"distribution02.jsonl")
    paired=list(slots.join(slots.programs(root/"duration01.jsonl"),matched))
    warehouse=list(shelves.rows(ref,subset,mix))
    save(out,"WAREHOUSE",shelves.table(warehouse))
    save(out,"EFFECTS",slots.summary(paired))
    print("Replaced",len(new),"different execution",len(changes),"in",len(all_rows))
    if changes:
        print(changes[:3])
