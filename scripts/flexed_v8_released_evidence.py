"""Physical check for a released reorder. No calls or image inference.

Keep empirical travel and shutter times separate from *simulated* uniform
reader answers. A change of order changes context. Actual replies cannot
be used to certify the other order. Retain failed or unsupported cases.
"""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8.referee import lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_release_control import PHASES,prior,inspect
from scripts import flexed_v8_material_ablation as engine
from scripts.flexed_v8_same_material import (
    RELEASE_GROUPS,TRANSFER_GROUPS,trial,controls,verified_run,Measured,Unsupported,ARM)

ORDERS=("unchanged","fixed-return","online-rule")


def entries(n):
    cfg=trial(n)
    home,_=verified_run(cfg,"flexed")
    events=lines(home/"scheduler.jsonl")
    moves=[e for e in events if e.get("stage")=="released-order"]
    if not moves:
        return
    inspect(events)
    sensor=controls(cfg)["inspection"]
    if not sensor.collective:
        raise ValueError("Expected an all-survey barrier for this control")
    # One event tape per task. Reconstruct only the actually released
    # set from the observed ledger. Only the simulated service sees it.
    release=moves[0]
    if (release["at"]!="S4" or release["before"]!=sorted(release["ready"])
            or release["step"]!=5):
        raise ValueError("Requires four prior survey decisions in order")
    mask=tuple("D%d"%k in release["ready"] for k in range(1,5))
    if sum(mask)!=len(release["ready"]):
        raise ValueError("Inconsistent work set")
    yield mask


def roll(n,mask,history,clock,seconds,write_s,order):
    if order not in ORDERS:
        raise ValueError("Unknown comparator")
    events=[]
    original=engine.Answers
    def provider(body,schema,answers,delay):
        body.action_clock=clock
        return original(body,schema,answers,delay)
    clock.missing=None
    try:
        with patch.object(engine,"Answers",provider):
            row=engine.run(n,mask,seconds,"full",history,
                           extras=dict(schedule_released=order=="online-rule"),
                           upload=write_s,omit_order=order!="fixed-return",examine=events.extend)
    except ValueError as exc:
        # The normal handback after an unknown physical edge has no
        # simulated planning reply. Do not invent one to finish the trip.
        if clock.missing and str(exc)=="Control requires a supported singleton task":
            raise Unsupported(clock.missing) from exc
        raise
    if clock.missing:
        raise Unsupported(clock.missing)
    if row["expired"]:
        raise Unsupported("calculation-limit")
    done=inspect(events)
    recipe=done["route"].split()
    due={"D%d"%i for i,v in enumerate(mask,1) if v}
    if (recipe[:3]!=["S2","S3","S4"] or recipe[-1]!="H" or
            set(recipe[3:-1])!=due or len(recipe)!=4+len(due) or row["P"]
            or row["calls"]!=5+len(due) or row["shots"]!=5+len(due)):
        raise ValueError("Different work or premature material")
    if order!="online-rule" and (done["checked"] or
            recipe[3:-1]!=sorted(due,reverse=order=="fixed-return")):
        raise ValueError("Override of comparator")
    return dict(row,**done)


def series():
    for n in RELEASE_GROUPS+TRANSFER_GROUPS:
        for bits in entries(n):
            h=prior(n)
            others=tuple(m for m in ARM if m!="flexed")
            for omit in (None,*others,"others"):
                remove=(others if omit=="others" else ((omit,) if omit else ()))
                clock=Measured(trial(n),omit_motion=remove)
                for service,setup in PHASES:
                    for order in ORDERS:
                        record=dict(group=n,source=("all" if not omit else "minus-"+omit),
                                    service=service,write=setup,policy=order)
                        try:
                            result=roll(n,bits,h,clock,service,setup,order)
                            yield dict(record,status="controlled",result=result)
                        except Unsupported as exc:
                            yield dict(record,status=str(exc),result={})


def table(data):
    for r in data:
        a=r["result"]
        yield dict({k:v for k,v in r.items() if k!="result"},
                   **{k:a.get(k) for k in ("route","elapsed","travel","wait","calls","shots",
                                            "cpu_ms","switches","gain")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("--table",type=Path)
    opt=p.parse_args()
    data=list(series())
    write(opt.raw,data)
    rows=list(table(data))
    if opt.table:
        save_table(opt.table,rows)
    for v in rows:
        if v["source"]=="all":
            print(*v.values())
