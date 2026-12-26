"""Held-out survey clocks conditional on an issued four-photo call.

The reference bank ends before 74. Retain every later matching response,
including nonanswers. A model answer calibrates the simulated trigger,
not the correctness of any new photograph. No new service request.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_choice_history import records,ARM,sequences,instruction
from scripts.flexed_v8_slot_benchmark import (ARMS,OPTIONAL,snapshots,sources,
            mission,augmented,design,save,lines)
from scripts.flexed_v8_matched_slot import measured,FRONT,Camera


def panels():
    for task in OPTIONAL:
        for n in (task-7,task):
            path,cfg,sensor=records(n)
            found=False
            for origin in ARM:
                seq=sequences(path,origin,{instruction(sensor):sensor.name("S1")})
                for entry in seq:
                    if (entry["stage"]!="initial" or entry["scope"]!="instrument"
                            or tuple(entry["views"])!=FRONT):
                        continue
                    found=True
                    label=entry["status"]
                    tag=dict(task=task,layout=n,source=origin,status=label,
                             seconds=entry["duration"],write_s=entry["write_s"])
                    if label!="complete":
                        yield dict(tag,mask=None)
                        continue
                    if (set(entry["value"])!=set(FRONT) or entry["write_s"] is None
                            or not 0<=entry["write_s"]<entry["duration"]<=45):
                        raise ValueError("Incomplete held-out measurement")
                    actual=entry["value"]
                    duty=(sensor.released(FRONT,actual) if not getattr(sensor,"pair_sources",False)
                          else {k for k,v in actual.items() if v is False})
                    yield dict(tag,mask="".join(str(int(k in duty)) for k in FRONT))
            if not found:
                yield dict(task=task,layout=n,source=None,status="absent",seconds=None,write_s=None,mask=None)


def run(inputs):
    clocks=augmented()
    bank=next(iter(snapshots()))[1]
    work={n:sources(n,bank,clocks) for n in OPTIONAL}
    scope=design()
    for i,panel in enumerate(inputs):
        if panel["mask"] is None:
            continue
        n=panel["task"]
        if panel["mask"] not in scope[n]:
            raise ValueError("Keep unfamiliar responses as a separate stress, not as a well-defined mass")
        cam=measured(Camera,dict(joint=dict(duration=[panel["seconds"]],write_s=[panel["write_s"]])))
        for j,m in enumerate(sorted(set(scope[n]))):
            for k in range(len(ARMS)):
                arm=ARMS[(k+j+i)%len(ARMS)]
                target=None if arm in ("local","broad") else "" if arm=="wait" else arm
                r=mission(*work[n],m,"ordinary",flags=dict(row_material=arm!="local",staged_quotes=True),
                            impose=True,intervene=target,calendar_class=cam)
                yield dict(index=i,task=n,arm=arm,**r)
        print("controlled",i,panel["layout"],panel["source"],flush=True)


def summarize(inputs,items):
    pop=design()
    store={(q["index"],q["mask"],q["arm"]):q for q in items}
    full=[i for i,v in enumerate(inputs) if v["mask"]]
    expected={(i,m,a) for i in full for m,a in product(set(pop[inputs[i]["task"]]),ARMS)}
    if (len(store)!=len(items) or set(store)!=expected or any(v["missing"] or v["thin"]
          or not v["complete"] or v["width"]!=4 or v["calls"]!=2+v["mask"].count("1") for v in items)):
        raise ValueError("Missing intervention or timing support")
    for i,item in enumerate(inputs):
        n=item["task"]
        if not item["mask"]:
            continue
        for a in ARMS:
            # The camera has returned no observation before first departure.
            sites={store[i,m,a]["action"] for m in set(pop[n])}
            if len(sites)!=1:
                raise ValueError("The same visible prefix has more than one decision")
        for use in ("as-returned","timing-only"):
            masks=[item["mask"]] if use=="as-returned" else pop[n]
            def avg(arm,fn):
                return mean(fn(store[i,m,arm]) for m in masks)
            def seconds(arm):
                return avg(arm,lambda row:row["elapsed"])
            broad=seconds("broad")
            yield dict(task=n,layout=item["layout"],origin=item["source"],scope=use,
              local=store[i,masks[0],"local"]["action"],chosen=store[i,masks[0],"broad"]["action"],
              distinct=len(set(masks)),seconds=broad,versus_wait=seconds("wait")-broad,
              versus_last=seconds("D4")-broad,versus_previous=seconds("local")-broad,
              versus_adjacent=seconds("D3")-broad,
              adopted_before_return=avg("broad",lambda r:r["timely"]),
              calls=avg("broad",lambda r:r["calls"]),
              all_expirations=sum(store[i,m,arm]["clipped"] for m in set(masks) for arm in ARMS))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    inputs=list(panels())
    raw=args.prefix.with_suffix(".jsonl")
    if not args.read:
        with raw.open("x") as f:
            for r in run(inputs):
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    result=list(summarize(inputs,lines(raw)))
    save(args.prefix,"ISSUED",inputs)
    save(args.prefix,"CLOCKS",result)
    print(Counter(v["status"] for v in inputs),len(lines(raw)))
