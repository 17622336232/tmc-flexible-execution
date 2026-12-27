"""Separate the common receipt repair from the best achievable schedule change."""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_duty_receipts import select,capture,run,NEGATIVES,save,canonical
from scripts.flexed_v8_history_flow import (prior,installed,filled,compare_policies,summary,
                                            GROUPS,PHASES,design)
from scripts.flexed_v8_notice_history import FULL,SOURCES,price
from scripts.flexed_v8_bundle_results import ARMS,panel,FIXTURES,CAMPUS


def project(row,cases):
    """No cross-role reward. At least one matching independent live camera."""
    a=row["together"]
    if (row["disagreement"] or len(a)!=len(cases) or
            any(x["status"]=="complete" or x["scope"]!="instrument" for x in a)):
        raise ValueError("Unexpected camera history")
    singles=[u for u in row["each"] if u["scope"]=="instrument" and u["status"]=="complete"]
    if not singles or not any(is_live for _,_,is_live,_ in cases):
        return row
    values=singles[0]["values"]
    if not all(canonical(x["values"])==canonical(values) for x in singles):
        return row
    goal=deepcopy(row)
    goal["together"]=[]
    worst=max(t for t,_,_,_ in cases)
    for r,(sec,write,live,v) in zip(a,cases):
        if r["duration"]!=[sec] or r["write_s"]!=[write] or canonical(v)!=canonical(values):
            return row
        if not live:
            # Retain a slower non-current service as downside only.
            continue
        sub=dict(r,status="complete",duration=[worst],values=v,observations=[
                 dict(scope="instrument",status="complete",outcome=v)])
        goal["together"].append(sub)
    return goal


def support(before):
    packets={}
    for item,src in select(SOURCES):
        if not src:
            continue
        photos=capture(*src)
        result=run(photos)
        if result["notice"]!="conditions":
            continue
        for change in NEGATIVES:
            r=run(photos,mutation=change)
            if r["passed"] or r["rows"] or r["home"] or r["admitted"]:
                raise ValueError("Disallowed proof")
        job=src[-1]
        sensor=src[1]["inspection"]
        returned={r["object_id"]:r["facts"][sensor.first] for r in job["output"]["records"]}
        fields=[returned[v["view"]] for v in job["input"]["question_photos"]]
        if (not result["passed"] or result["home"] or result["rows"]!=4 or
                result["remaining"].split()!=sorted("D"+k[1:] for k in returned
                                                     if sensor.matches(returned[k]))):
            raise ValueError("Missing remaining check")
        packets.setdefault(item["task"],[]).append((
            job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"],
            job["connection_phase_seconds"]["submitted"],item["attachment"]=="current",fields))
    rows=[]
    for row in before["series"]:
        n=FULL[int(row["block"].split("-")[-1])]
        rows.append(project(row,packets[n]) if n in packets else row)
    return dict(before,series=rows)


def ceiling(old):
    """Impossible hindsight bounds over already executed *complete* programs only."""
    for n,masks in design().items():
        def duration(cell,arm):
            return panel(old,cell,arm)["elapsed"]
        cells=[(n,m,f,c) for m,f,c in product(masks,FIXTURES if n in CAMPUS else ("",),PHASES)]
        def average(arm,phase=None):
            return mean(duration(v,arm) for v in cells if not phase or v[3]==phase)
        pool=ARMS[4:]
        global_choice=min(pool,key=average)
        yield dict(task=n,cells=len(set(cells)),automatic=average("automatic"),
               whole=average("whole"),srdrone=average("srdrone"),typefly=average("typefly"),
               reverse_srdrone=average("reverse-srdrone"),by_family=average(global_choice),
               family_choice=global_choice,by_clock=mean(min(average(a,t) for a in pool) for t in PHASES),
               exact=mean(min(duration(v,a) for a in pool) for v in cells),
               distinct=len({panel(old,cells[0],a)["arm"] for a in pool}))


def simulate(prefix,diagnostic=False):
    params=filled()
    before=prior()
    after=support(before)
    designs={}
    decisions=[]
    for label,bank in (("old",before),("new",after)):
        params[0]=bank
        configs={}
        for n in GROUPS:
            src,places,opts,papers=installed(n,params)
            configs[n]=(src,places,dict(opts,prove_duties=True),papers)
            flags=dict(prove_duties=True,reference_stress=True,count_matched_tail=True,
                       worst_tail_fallback=True)
            decisions.append(dict(task=n,history=label,**price(n,bank,params[1],flags=flags)))
        designs[label]=configs
    save(prefix,"DECISIONS",decisions)
    changed={n for n in GROUPS if len({q["width"] for q in decisions if q["task"]==n})>1}
    print("Changed",sorted(changed),flush=True)
    if not changed:
        return
    old,trials=compare_policies(prefix,designs,changed,diagnostic=diagnostic)
    table=[]
    for label,result in trials.items():
        first={r["task"]:r["width"] for r in decisions if r["history"]==label}
        misses=sum(r["clipped"] for r in result.values())
        if any(not r["clipped"] and r["width"]!=first[r["task"]] for r in result.values()):
            raise ValueError("Unsupported release at departure")
        print(label,len(result),"misses",misses)
        table.extend(dict(history=label,**v) for v in summary(old,result))
    save(prefix,"SCHEDULE",table)
    limit=list(ceiling(old))
    save(prefix,"LIMIT",limit)
    print({q:mean(x[q] for x in limit) for q in ("automatic","whole","by_family","by_clock","exact")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    simulate(args.prefix,args.read)
