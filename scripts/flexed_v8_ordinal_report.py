"""Compare policies with common per-request clocks and preserve coverage."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from functools import lru_cache
from math import fsum
from pathlib import Path
from scripts import flexed_v8_ordinal as ex
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_shift_report import weights


@lru_cache(None)
def verified():
    reference,affected = ex.defined()
    rows,wall = ex.sealed(ex.TARGET,list(ex.tasks()),ex.signature())
    fresh = {ex.identity(r):r for r in rows}
    earlier,stress = defaultdict(dict),defaultdict(dict)
    checks = defaultdict(Counter)
    initial = defaultdict(set)
    for key,old in reference.items():
        n,mask,f,phase,arm = key
        r = fresh.get(key,old)
        bill = checks[n,arm]
        bill["cases"] += 1
        bill["old_mismatch"] += not ex.same(old)
        bill["executed"] += int(key in fresh)
        bill["shared"] += int(key not in fresh)
        bill["failed"] += not r["complete"]
        if ((key in fresh)!=(arm=="flexed" or (n,arm) in affected)
                or not ex.same(r) or r["actual_requests"]):
            raise ValueError("Unmatched service or coverage")
        if r["complete"]:
            if (r["observed"]!=[q[0] for q in r["clock_receipts"]] or
                    not r["reviewed"] or r["legs"][-1]!="H" or r["calls"]!=len(r["observed"])+1
                    or r["calls"]>14 or r["elapsed"]>720. or r["travel"]>240. or
                    abs(6+sum(v[1] for v in r["clock_receipts"])-r["overlap"]-r["wait"]
                        -r.get("cpu_hidden_ms",0)/1000)>2.e-5):
                raise ValueError("Different task endpoint or charge")
            if arm in ex.USER:
                issued(r)
                q = r["initial"]
                sheet = ex.tables()[arm]
                if r["input_history"]!=sheet.observed:
                    raise ValueError("Different history")
                if q["why"]!="calculation-limit":
                    initial[n,arm].add((tuple(r["observed"][0]),tuple(q.get("return_order",())),
                                          q.get("training_source")))
                else:
                    bill["limited"] += 1
                if q.get("changed"):
                    v = q["scores"]["survey"]
                    if (not q["historical"] or q["training_source"]!=sheet.observed or
                       q["compute_s"]>=.04 or not v["accepted"] or v["gain_s"]<=.25 or
                       v["risk_delta"]>0 or not all(q[k]["ok"] for k in ex.sequence.prepared_guards())):
                        raise ValueError("Changed without permission")
            bill["grouped"] += int(len(r["observed"][0])==4)
        matrix = earlier if phase.startswith("base/") else stress
        matrix[key[:-1]][arm] = r
    if len(initial)!=21 or any(len(v)!=1 for v in initial.values()):
        raise ValueError("Unexplained opening change")
    fields = ("cases","executed","shared","old_mismatch","failed","limited","grouped")
    coverage = [dict(task=n,method=a,**{k:c[k] for k in fields}) for (n,a),c in sorted(checks.items())]
    return earlier,stress,coverage,wall


def score(data):
    design = {n:Counter(m) for n,m in ex.train.lab.sim.design().items()}
    clocks = {key:v[0] for key,v in ex.environment.held().items()}
    for scope in ("all","same-role"):
        subset = [k for k in data if scope=="all" or clocks[k[3].split("/")[1]]==k[0]]
        for n in [0]+sorted({k[0] for k in subset}):
            selected = [k for k in subset if n in (0,k[0])]
            w = weights(selected,design,clocks)
            def cost(r):
                return r["elapsed"] if r["complete"] else 720.
            for arm in ex.MODES:
                records = [data[k][arm] for k in selected]
                def avg(fn):
                    return fsum(w[k]*fn(data[k][arm],data[k]["flexed"]) for k in selected)
                def metric(name):
                    return avg(lambda r,h:r[name]) if all(name in r for r in records) else None
                yield dict(scope=scope,task=n,arm=arm,rows=len(records),
                     success=sum(r["complete"] for r in records),
                     total_s=avg(lambda r,h:cost(r)),saving=avg(lambda r,h:cost(r)-cost(h)),
                     faster=avg(lambda r,h:cost(h)<cost(r)),
                     rate20=avg(lambda r,h:(r["complete"] and h["complete"] and cost(h)<=.8*cost(r))),
                     wait=metric("wait"),travel=metric("travel"),calls=metric("calls"),
                     algorithm_ms=metric("cpu_ms"),photos=metric("shots"),P=metric("P"),
                     G=metric("G"),used=metric("used"),timely=metric("timely"),
                     grouped=sum(len(v["observed"][0])==4 for v in records if v.get("observed")),
                     price_limit=sum(v.get("initial",{}).get("why")=="calculation-limit" for v in records))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("out",type=Path)
    dest = p.parse_args().out
    original, conditions, coverage, wall = verified()
    primary = list(score(original))
    sets, matrix = ex.sequence.ledger(conditions)
    serial = ex.sequence.evaluate(sets)
    for name,values in (("RESULTS",primary),("SEQUENCE",serial),("STATES",matrix),
                       ("COVERAGE",coverage),("WALL",wall)):
        ex.train.save(dest,name,values)
    print("executed",sum(r["executed"] for r in coverage))
    for v in primary:
        if v["scope"]=="all" and (not v["task"] or v["arm"] in ex.MODES[:3]):
            print(v["task"],v["arm"],v["success"],round(v["total_s"],3),v["price_limit"])
    for v in serial:
        if v["by"]=="all":
            print(v["scenario"],v["arm"],round(v["total"],3))
