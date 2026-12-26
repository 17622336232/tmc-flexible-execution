"""Aggregate paired terminal controls only after a full design check.

No simulator, live service, or scene state is used here. Each terminal
job covers four primary observations, then every released detail.
"""
import csv
from argparse import ArgumentParser
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean,median

from scripts.flexed_v8_cohort_report import save_table


def load(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finite(row,name):
    x=float(row[name])
    if not isfinite(x) or x<0:
        raise ValueError("Invalid measurement")
    return x


def terminal(rows,historical=False):
    arms=("previous","joint") if historical else ("previous","release-only","joint")
    levels=set(range(1,10)) if historical else {1.,4.5,9.25,14.}
    dropped=set()
    table={}
    for r in rows:
        level=int(r["sweep"]) if historical else float(r["service_s"])
        if r.get("why"):
            if (not historical or r["why"]!="unsupported-timeout" or level not in levels
                    or level in dropped or any(v for k,v in r.items() if k not in ("sweep","why"))):
                raise ValueError("Missing timing support")
            dropped.add(level)
            continue
        key=(r["mask"],level,int(r["panel"]),r["arm"])
        amount=4+r["mask"].count("1")
        if key in table or int(r["issued"])!=amount or int(r["admitted"])!=amount:
            raise ValueError("Incomplete or duplicate observation")
        if (int(r["initial"]) not in (1,4)
                or not 0<=int(r["accepted"])<=min(1,int(r["ready"]),amount-4)
                or not 0<=int(r["repriced"])<=int(r["price"])<=int(r["checked"])
                or r["arm"]!="joint" and int(r["price"])):
            raise ValueError("Invalid counters")
        for k in ("elapsed_s","cpu_ms","wait_s","motion_s","expired","calls"):
            finite(r,k)
        table[key]=r
    cells=list(product((format(i,"04b") for i in range(16)),sorted(levels-dropped),range(1,5)))
    if not cells or set(table)!={k+(a,) for k in cells for a in arms}:
        raise ValueError("Mismatched simulation grid")
    for a in arms:
        data=[table[k+(a,)] for k in cells]
        original=[table[k+("previous",)] for k in cells]
        ref="release-only" if not historical and a=="joint" else "previous"
        baseline=[table[k+(ref,)] for k in cells]
        def total(key):
            return sum(int(r[key]) for r in data)
        diff=[float(x["elapsed_s"])-float(y["elapsed_s"]) for x,y in zip(original,data)]
        increment=[float(x["elapsed_s"])-float(y["elapsed_s"]) for x,y in zip(baseline,data)]
        yield dict(history="past-survey" if historical else "favorable",arm=a,
                   omitted_panels=len(dropped),supported=len(data),
                   elapsed_s=round(mean(float(r["elapsed_s"]) for r in data),6),
                   with_cpu_s=round(mean(float(r["elapsed_s"])+float(r["cpu_ms"])*.001 for r in data),6),
                   avg_wait_s=round(mean(float(r["wait_s"]) for r in data),6),
                   avg_calls=round(mean(float(r["calls"]) for r in data),6),
                   initial_four=sum(int(r["initial"])==4 for r in data),
                   checked=total("checked"),pricing_available=total("price"),repriced=total("repriced"),
                   accepted=total("accepted"),expired=total("expired"),
                   versus=ref,changed_advances=sum(x["launches"]!=y["launches"] for x,y in zip(baseline,data)),
                   incremental_s=round(mean(increment),6),saved_vs_previous_s=round(mean(diff),6),
                   faster=sum(x>.0001 for x in diff),slower=sum(x<-.0001 for x in diff),
                   max_loss_s=round(max(0.,-min(diff)),6))


def pressure(rows):
    from scripts.flexed_v8_field_protocol import GROUPS,SOURCES
    from scripts.flexed_v8_stage_control import masks
    groups={}
    for r in rows:
        key=int(r["group"]),int(r["case"])
        n=int(r["event"])
        if n!=groups.get(key,0)+1 or r["hard_after"] not in ("W",""):
            raise ValueError("Incomplete quote series or changed late action")
        groups[key]=n
    if set(groups)!={(n,i) for n,s in zip(GROUPS,SOURCES) for i,_ in enumerate(masks(s),1)}:
        raise ValueError("Missing stress group")
    for phase,arm,key,soft in ((1,"old","old_projections","soft_before"),(2,"staged","new_projections","soft_after")):
        yield dict(arm=arm,cases=len(groups),positions=len(rows),
                   cpu_median_ms=round(median(finite(v,"phase%d_ms"%phase) for v in rows),6),
                   projections=sum(int(r[key]) for r in rows),stressed=sum(bool(v[soft]) for v in rows),
                   soft_waits=sum(v[soft]=="W" for v in rows),
                   hard_waits=sum(v["hard_after"]=="W" for v in rows) if phase==2 else "")


if __name__=="__main__":
    parser=ArgumentParser()
    for name in ("stress","past","quotes","terminal_table","quote_table"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    pairs=list(terminal(load(args.stress)))+list(terminal(load(args.past),True))
    quote=list(pressure(load(args.quotes)))
    save_table(args.terminal_table,pairs)
    save_table(args.quote_table,quote)
