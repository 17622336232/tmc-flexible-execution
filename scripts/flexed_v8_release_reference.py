"""One offline falsification control for the all-row reorder effect.

Same verified receiver, permissions, resource proof, singleton camera and
post-move wait policy. Fix the *released* order on the reverse survey.
Only the choice of order is replaced. The live scheduler never imports this.
"""
from argparse import ArgumentParser
from csv import DictReader,DictWriter
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from research.flexed_v8 import receipt_swap
from research.flexed_v8.conditional_choice import reserve
from research.flexed_v8.dual_sensor import opposite
from scripts.flexed_v8_release_control import run,masks,PHASES,prior,read,write
from scripts.flexed_v8_material_protocol import FORECAST_GROUPS,trial,controls


def reverse(plan,facts,later,frame,schema,costs,opt,*,ready,until):
    before=tuple(k for k in plan.follow if k not in facts and facts.get(opposite(k)) is True)
    keep=dict(selected="hold-order",before=before,order=before,why="scope")
    if (not plan.follow_implicit or frame.pending or plan.named or plan.combine_follow
            or not plan.advance or not plan.delay or not plan.finish or frame.at not in facts
            or not 2<=len(ready)<=4 or set(ready)!=set(before) or len(ready)!=len(before)
            or any(type(facts.get(k)) is not bool for k in plan.order)
            or plan.immediate_follow and plan.immediate_follow not in facts):
        return keep
    order=tuple(opposite(k) for k in reversed(plan.order) if opposite(k) in ready)
    if order==before or set(order)!=set(ready):
        return keep
    alt=replace(plan,follow=order+tuple(k for k in plan.follow if k not in ready))
    entry=replace(frame,seconds=frame.seconds-opt["compute_ms"]*.001)
    proofs=[]
    for p,seq in ((plan,before),(alt,order)):
        paths={p.route(facts,w,later) for w in p.active_bits(facts)}
        if paths!={tuple((k,) for k in seq)}:
            return keep
        proof=reserve(paths,entry,costs.goals,opt,approach_first=True,until=until)
        if not proof["ok"]:
            return keep
        proofs.append(proof)
    if perf_counter()>=until:
        return keep
    return dict(selected="reorder",why="fixed-reverse",before=before,order=order,
                reference=proofs[0],proof=proofs[1])


def sample():
    ns=[n for n in FORECAST_GROUPS if controls(trial(n))["inspection"].collective]
    with patch.object(receipt_swap,"order_released",reverse):
        for n in ns:
            h=prior(n)
            for bits,(t,u) in product(masks(n),PHASES):
                events=[]
                v=run(n,bits,t,"full",h,extras=dict(schedule_released=True),
                      upload=u,omit_order=True,examine=events.extend)
                receipts={e["step"]:e for e in events if e["event"]=="pair-follow"}
                switches=[e for e in events if e.get("stage")=="released-order" and e["selected"]=="reorder"]
                for e in switches:
                    step=e["step"]
                    if (not e["proof"]["ok"] or not e["reference"]["ok"] or e["compute_s"]>=.04
                            or sorted(receipts[step]["remaining"])!=sorted(e["order"])
                            or receipts[step]["next"]!=e["order"][0]
                            or {k for i,r in receipts.items() if i<=step for k in r["served"] if k.startswith("S")}
                               !={"S1","S2","S3","S4"}):
                        raise ValueError("Invalid reverse control")
                yield dict(v,setup=u,route=" ".join(e["next"] for e in receipts.values()),switches=len(switches))


def compare(rows):
    with Path("docs/FLEXED_V8_RELEASE_CONTROL.csv").open(newline="") as f:
        src={(int(r["group"]),r["pattern"],float(r["service_s"]),float(r["upload_s"])):r
             for r in DictReader(f) if controls(trial(int(r["group"])))["inspection"].collective}
    for v in rows:
        r=src.pop((v["scope"],v["case"],v["seconds"],v["setup"]))
        if (int(r["calls"])!=v["calls"] or v["P"] or v["expired"]
                or sorted(v["route"].split())!=sorted(r["new_route"].split())):
            raise ValueError("Inconsistent evidence or launch")
        yield dict(group=r["group"],pattern=r["pattern"],service_s=r["service_s"],upload_s=r["upload_s"],
                   switches=v["switches"],reference_s=v["elapsed"],reference_wait_s=v["wait"],
                   reference_route=v["route"],reference_cpu_ms=v["cpu_ms"],chosen_route=r["new_route"],
                   chosen_s=r["new_s"],chosen_wait_s=r["new_wait"],
                   extra_s=round(float(r["new_s"])-v["elapsed"],6))
    if src:
        raise ValueError("Incomplete comparison")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--table",type=Path)
    a=p.parse_args()
    data=read(a.file) if a.read else list(sample())
    if not a.read:
        write(a.file,data)
    rows=list(compare(data))
    print(len(rows),sum(int(r["switches"]) for r in rows),
          [round(mean(float(r[k]) for r in rows),6) for k in ("reference_s","chosen_s","extra_s")],
          [(r["pattern"],r["extra_s"]) for r in rows if r["extra_s"]])
    if a.table:
        with a.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
