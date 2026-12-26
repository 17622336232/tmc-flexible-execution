"""Separate a physical approach, its exposure, and the remaining route.

All six mandatory sweeps take the same four-photo *first* question.
The named search is outside this controlled manipulation. Do not grant
new conditional reads. A paired motion-only control stops the same
authorized flight before the shutter, then waits for the actual answer.
"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_preference_control import (
    GROUPS,SOURCES,masks,archive,study,entry,read,BANK,PHASES,prior,evaluate,save_table)

VARIANTS={"wait":dict(disable_material=True,disable_forward=True),
          "approach":dict(disable_forward=True,movement_only=True),
          "photograph":dict(disable_forward=True),
          "other":dict(disable_material=True),
          "full":{}}
TASKS=tuple((n,s) for n,s in zip(GROUPS,SOURCES) if study(n)["transfer"].get("scope")!="one")


def controls():
    records=list(archive())
    for n,s in TASKS:
        offer=deepcopy(entry(n,"flexed",protocol=study))
        offer["work"].update(on_read="together",on_follow="each")
        h=prior(s,read(BANK))
        for bits,p in product(masks(s),PHASES):
            for arm,v in VARIANTS.items():
                options=dict(v,release_geometry=True,disable_grouping=True)
                yield evaluate(n,bits,p,arm,offer,h,records,extra=options)
        print("closed",n,flush=True)


def validate(rows):
    book={(v["group"],v["mask"],v["phase"],v["arm"]):v for v in rows}
    expect={(n,"".join(str(int(b)) for b in bits),p) for n,s in TASKS for bits,p in product(masks(s),PHASES)}
    if len(rows)!=len(book) or set(book)!={k+(a,) for k in expect for a in VARIANTS}:
        raise ValueError("Unpaired controls")
    for k in sorted(expect):
        data=[book[k+(v,)] for v in VARIANTS]
        w,m,b,g,f=data
        if (any(not x["complete"] or x["first_width"]!=4 or not 2<=x["calls"]<=14
                or x["adopted"]!=4+k[1].count("1") or x["calls"]!=2+k[1].count("1")
                or not 0<=x["timely"]<=x["adopted_pictures"]<=x["early_pictures"]<=x["P"]<=1
                for x in data) or w["P"] or w["G"] or m["early_pictures"] or g["P"] or m["G"] or b["G"]):
            raise ValueError("Changed task or intervention")
        paired=m["approaches"]==b["approaches"] and m["ordered_questions"]==b["ordered_questions"]
        if paired and not b["early_pictures"] and abs(m["elapsed"]-b["elapsed"])>.0001:
            raise ValueError("Unmatched continuity")
        def saved(x,y):
            return round(x["elapsed"]-y["elapsed"],6)
        yield dict(group=k[0],mask=k[1],phase=k[2],paired=paired,asked=b["calls"],
                   launched=b["P"],exposed=b["early_pictures"],adopted=b["adopted_pictures"],
                   timely=b["timely"],interrupts=sum(x["expired"] for x in data),
                   motion_s=saved(w,m),shutter_s=saved(m,b) if paired else "",
                   measured_s=round(b["clocked_shutter_s"],6),photo_vs_wait_s=saved(w,b),
                   added_p_s=saved(g,f),forward_vs_wait_s=saved(w,g),full_vs_wait_s=saved(w,f),
                   final_adopted=f["timely"],full_s=f["elapsed"],wait_s=w["elapsed"],
                   full_with_cost_s=round(f["elapsed"]+.001*f["cpu_ms"],6),
                   wait_with_cost_s=round(w["elapsed"]+.001*w["cpu_ms"],6),
                   fallback_steps=sum(x["missing_steps"] for x in data),
                   sparse_steps=sum(x["sparse_steps"] for x in data))


def summary(items):
    for name,values in (("group",[n for n,_ in TASKS]),("phase",PHASES),("timely",[False,True]),
                        ("coverage",["all","well-measured"])):
        for v in values:
            sample=[r for r in items if (r[name]==v if name!="coverage" else
                    v=="all" or not (r["fallback_steps"] or r["sparse_steps"]))]
            matched=[r for r in sample if r["paired"]]
            def avg(key,sub=sample):
                return round(mean(t[key] for t in sub),6) if sub else ""
            yield dict(scope=name,value=v,total=len(sample),same_route=len(matched),
                       launched=sum(t["launched"] for t in sample),exposed=sum(t["exposed"] for t in sample),
                       adopted=sum(t["adopted"] for t in sample),timely=sum(t["timely"] for t in sample),
                       motion_s=avg("motion_s",matched),shutter_s=avg("shutter_s",matched),
                       measured_s=avg("measured_s",matched),photo_vs_wait_s=avg("photo_vs_wait_s"),
                       additional_to_other_s=avg("added_p_s"),other_vs_wait_s=avg("forward_vs_wait_s"),
                       full_vs_wait_s=avg("full_vs_wait_s"),
                       with_cost_s=round(avg("wait_with_cost_s")-avg("full_with_cost_s"),6) if sample else "",
                       extra_cost_cases=sum(t["photo_vs_wait_s"]<-.0001 for t in sample),
                       faster_cases=sum(t["photo_vs_wait_s"]>.0001 for t in sample),
                       timing_expirations=sum(t["interrupts"] for t in sample))


def same_receipts():
    """Only the shutter is held. Preserve ordinary GPT responses, widths,
    visible facts, the actual attachment roles and the measured legs.
    Each bound replay needs the original physical commitments first.
    """
    from scripts.flexed_v8_field_replay import Measured,Transcript,Unsupported,lines,once
    from scripts.flexed_v8_field_protocol import BASE,old
    def approach(items):
        return [(e["step"],e["origin"],e["site"],e["selected"]) for e in items if e["event"]=="advance"]
    for n in SOURCES+GROUPS:
        later=n in GROUPS
        cfg=study(n) if later else old(n)
        log=lines(BASE/cfg["id"]/"flexed/private/robot/scheduler.jsonl")
        actual=approach(log)
        count=sum(k.startswith("P") for *_,k in actual)
        row=dict(group=n,advances=count,status="no-local-advance",elapsed_s="",motion_only_s="",
                 shutter_s="",requests="",reason="")
        if count:
            try:
                tape=Measured(n) if later else Transcript(n)
                h=prior(SOURCES[GROUPS.index(n)] if later else n,read(BANK))
                def check(trace):
                    if approach(trace)!=actual:
                        raise Unsupported("changed-commitments")
                base=once(n,tape,"full",history=h,watch=check)
                held=once(n,tape,"full",history=h,watch=check,changes=dict(movement_only=True))
                if abs(base["movement_s"]-held["movement_s"])>.0001:
                    raise Unsupported("changed-travel")
                row.update(status="supported",elapsed_s=base["elapsed_s"],motion_only_s=held["elapsed_s"],
                           shutter_s=round(held["elapsed_s"]-base["elapsed_s"],6),requests=base["calls"])
            except Unsupported as exc:
                row.update(status="unsupported",reason=str(exc))
        yield row


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--cases",type=Path)
    p.add_argument("--measured",type=Path)
    p.add_argument("--read",action="store_true")
    a=p.parse_args()
    if not a.read:
        with a.path.open("x",encoding="utf-8") as f:
            for r in controls():
                print(json.dumps(r,allow_nan=False),file=f)
    with a.path.open() as f:
        rows=list(validate([json.loads(s) for s in f]))
    if a.cases:
        save_table(a.cases,rows)
    if a.measured:
        save_table(a.measured,list(same_receipts()))
    save_table(a.table,list(summary(rows)))
    print(list(summary(rows))[-2:])
