"""Partial identification from actual accepted records, not scene truth.

Question: Can the earlier dual-predicate logs certify which side prunes
more inspections? Do not treat unvisited fixtures as absences. Conflicting
views across the same layout stay unknown as well.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_joint_protocol import BASE,study,ARM
from scripts.flexed_v8_stage_bank import HISTORY,layout_checks
from scripts.flexed_v8_material_protocol import FORMAT,controls
from scripts.flexed_v8_dual_frontier import summary,CLOCKS
from scripts.flexed_v8_cohort_report import save_table


def observations(root,sensor,cfg):
    seals=read(root/"digests.json")
    path=root/"private/robot"
    receipts={v["call"]:v for v in lines(path/"scheduler.jsonl") if v["event"]=="receipt"}
    sites=("S1","S2","S3","S4")
    for i,job in enumerate(lines(path/"model_calls.jsonl"),1):
        data=job["input"]
        shown=shown_ids(data)
        receipt=receipts.get(i,{})
        if job.get("error") or not receipt.get("accepted"):
            continue
        if (job["model"]!=cfg["model"] or job["reasoning_effort"]!=cfg["effort"]
                or data["authorized_task"]!=cfg["instruction"] or receipt["t"]<job["return_monotonic_seconds"]
                or len(shown)!=len(job["image_sha256"])):
            raise ValueError("Historical observer changed")
        for record in (job["output"].get("records") or []):
            pic=record.get("evidence_image_id")
            for k,fields in sensor.fields(record,sites):
                if k not in receipt["accepted"] or shown.count(pic)!=1:
                    continue
                for ext in (".json",".jpg"):
                    if digest(path/(pic+ext))!=seals["private/robot/"+pic+ext]:
                        raise ValueError("Unverified photograph")
                meta=read(path/(pic+".json"))
                if (meta["key"]!=k or meta["image_id"]!=pic or
                        meta["received"]>job["dispatched_monotonic_seconds"] or
                        meta["sha256"]!=job["image_sha256"][shown.index(pic)] or
                        meta["sha256"]!=digest(path/(pic+".jpg"))):
                    raise ValueError("Unbound photograph")
                valid=not receipt.get("conflict") and not receipt.get("violations")
                expected=not fields["blocked"] if k.startswith("S") else fields["extinguisher_present"]
                yield k,expected if valid and fields["possible"] is expected else None


def samples():
    base=study(79)
    sensor=controls(base)["inspection"]
    if not base["instruction"].endswith(FORMAT):
        raise ValueError("Not the same predicate")
    seen=set()
    for n in HISTORY:
        folder=BASE/("row-cross%02d"%n)
        reg=read(folder/"registration.json")
        cfg=reg["config"]
        if cfg["transfer"]!=base["transfer"] or cfg["instruction"] not in (
                base["instruction"],base["instruction"][:-len(FORMAT)]):
            continue
        if reg["world"] in seen:
            raise ValueError("Duplicate observation block")
        seen.add(reg["world"])
        layout_checks(folder,cfg)
        sets=defaultdict(set)
        for arm in ARM:
            for k,v in observations(folder/arm,sensor,cfg):
                sets[k].add(v)
        yield {k:next(iter(group)) for k,group in sets.items() if len(group)==1 and None not in group}


def consistent(known,role):
    other=[(str(int(known[k])),) if k in known else ("0","1") for k in (role+str(i) for i in range(1,5))]
    return ["".join(v) for v in product(*other)]


def support(data,observed):
    list(summary(data))
    by={(v["profile"],v["primary"],v["secondary"],v["role"]):v for v in data}
    if not observed:
        raise ValueError("No matching layouts")
    for clock in CLOCKS:
        intervals=[]
        for state in observed:
            masks=list(product(consistent(state,"S"),consistent(state,"D")))
            def cost(g,f,arm):
                r=by[clock,g,f,arm]
                if not r["complete"]:
                    raise ValueError("Insufficient coverage")
                return r["elapsed"]+r["cpu_ms"]*.001
            counts=[g.count("1")-f.count("1") for g,f in masks]
            gain=[cost(g,f,"proposal")-cost(g,f,"alternate") for g,f in masks]
            intervals.append((len(masks),min(counts),max(counts),min(gain),max(gain)))
        cases,min_n,max_n,min_t,max_t=zip(*intervals)
        def stats(letter):
            return sum(k.startswith(letter) for s in observed for k in s)
        yield dict(profile=clock,blocks=len(observed),stations=len(observed)*4,
                   front_known=stats("S"),side_known=stats("D"),compatible=sum(cases),
                   min_equivalent_photos=round(mean(min_n),5),max_equivalent_photos=round(mean(max_n),5),
                   min_s=round(mean(min_t),6),max_s=round(mean(max_t),6),
                   clearly_side=sum(a>0 for a in min_t),clearly_front=sum(a<0 for a in max_t))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("ledger",type=Path)
    p.add_argument("--table",type=Path)
    a=p.parse_args()
    results=list(support(lines(a.ledger),list(samples())))
    if a.table:
        save_table(a.table,results)
    print(*results,sep="\n")
