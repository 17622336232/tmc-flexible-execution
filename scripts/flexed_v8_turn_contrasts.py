"""Three legal treatments of the same synthetic close-up instruction.

A fourth cell, deferring the suggested return without having collected
a different required front, is forbidden by the work agreement. Do not
count it as an independent observation. All settings have equal rights
to retain pictures and rebook a remaining block.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_turn_boundary import check,CFG
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_integrity import paused_evidence
from scripts.flexed_v8_packet_replay import verified

SETTINGS=(("wait","held-first",False),("priority","move-S5",True),("both","move-S5",False))


def archive():
    rows=[]
    for group in [BASE/("row-dev%d"%i) for i in range(15,19)]+[BASE/"row-pressure03",BASE/"row-pressure04"]:
        cfg=read(group/"registration.json")["config"]
        for arm in cfg["order"]:
            ep=group/arm
            source=verified(ep)
            if not (ep/"private/robot/scheduler.jsonl").exists():
                continue
            journal=lines(source("private/robot/scheduler.jsonl"))
            for q in journal:
                if q["event"]!="postponed" or q.get("reason")!="confirmed-forward-sweep":
                    continue
                n=q["step"]
                raw=lines(source("private/robot/model_calls.jsonl"))[n-1]
                actual=read(source("private/flight/"+q["exposure"]+".json"))
                check_cfg=dict(cfg,policy=dict(cfg["policy"],strict_sweep_receipt=True))
                # Counterfactual timing requirement, not a retroactive grant.
                paused_evidence(ep,check_cfg,read(source("grade.json"))["strict"])
                rows.append(dict(group=group.name,arm=arm,seal=digest(ep/"digests.json"),
                         call=n,suggested=q["site"],first=actual["key"],
                         available_before_s=raw["return_monotonic_seconds"]-actual["received"],
                         count=len(raw["input"]["pending_surveys"]),
                         new_contract_in_force=bool(cfg["policy"].get("strict_sweep_receipt"))))
    return rows


def run():
    reg=read(BASE/"row-dev18"/"registration.json")
    prior=Path(reg["config"]["history"])
    h=read(prior)
    if digest(prior)!=reg["files"][str(prior)] or any("row-dev18/" in k for k in h["sources"]):
        raise ValueError("Different history")
    results=[]
    for i,j in product(range(1,4),range(4,7)):
        for method in ("flexed","without-history"):
            for setting,stop,dis in SETTINGS:
                r=check(h,stop,"ordinary",fix=True,no_defer=dis,method=method,first=i,later=j)
                # Do not suppress a merged read that is legal in one arm only.
                results.append(dict(r,setting=setting,method=method))
    archived=archive()
    return dict(rows=results,archive=archived,history=digest(prior),
          code={str(f):digest(f) for f in (Path(__file__),CFG,Path("scripts/flexed_v8_turn_boundary.py"),
            Path("research/flexed_v8/pause_audit.py"),Path("research/flexed_v8/survey_pause.py"),
            Path("research/flexed_v8/mobile_execution.py"),Path("research/flexed_v8/sweep_runtime.py"))},
          scope="Synthetic pictures, replies and control. Same pending gate fixed at S5 for both moving settings. "
                "No service-time grade. Archive rows check historic photo availability, not the meaning of a grant.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=run()
    write(args.out,result)
    for key in ("flexed","without-history"):
        for v,_,_ in SETTINGS:
            arms=[r for r in result["rows"] if r["method"]==key and r["setting"]==v]
            print(key,v,len(arms),sum(r["complete"] for r in arms),
                  Counter(r["calls"] for r in arms),sum(r["postponed"] for r in arms),
                  sum(r["violation"] for r in arms),sum(len(r.get("rejected",[])) for r in arms))
    states=result["archive"]
    print("Earlier cases",len(states),min(r["available_before_s"] for r in states),
              max(r["available_before_s"] for r in states))
