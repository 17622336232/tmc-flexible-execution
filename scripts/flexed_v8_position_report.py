"""Preserve every intervention, plus separately report common executed openings."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from math import fsum
from pathlib import Path
from scripts import flexed_v8_position_control as experiment
from scripts.flexed_v8_position_control import train, original, sealed, identity
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_shift_report import weights


@lru_cache(None)
def review():
    data, wall = sealed(experiment.TARGET,list(experiment.tasks()),experiment.signature())
    grouped = {k:{"historical":v} for k,v in experiment.controls().items()}
    for r in data:
        key = identity(r)[:-1]
        if r["arm"] in grouped[key] or r["actual_requests"]:
            raise ValueError("Duplicate or real execution")
        grouped[key][r["arm"]] = r
        if not r["complete"]:
            continue
        issued(r)
        old = grouped[key]["historical"]
        if not r["position_events"]:
            if r["initial"]["why"]!="calculation-limit" or r["width"]!=1:
                raise ValueError("Unexplained missing opening")
            continue
        event, = r["position_events"]
        if (r["observed"][0]!=old["observed"][0] or event["sites"]!=r["observed"][0] or
            r["initial"].get("return_order")!=old["initial"].get("return_order") or
            r["clock_receipts"][0]!=old["clock_receipts"][0] or event["visible"] or
            event["at"]!=event["sites"][-1] or
            event["selected"]!="W" and not event["certified"] or
            r["arm"]=="wait" and (event["selected"]!="W" or r["P"])):
            raise ValueError("Different initial reading, access or follow order")
        if sorted(x for group in r["observed"] for x in group)!=sorted(x for group in old["observed"] for x in group):
            raise ValueError("Lost final obligation")
    return grouped,wall


def matched(cell):
    return all(r["complete"] and (mode=="historical" or (r["position_events"]
              and (mode!="exchangeable" or
                   r["position_events"][0]["averaged"]==4 and not r["position_events"][0]["restricted"])))
              for mode,r in cell.items())


def score(cells):
    mass = {n:Counter(m) for n,m in train.lab.sim.design().items()}
    clock = {k:v[0] for k,v in original.held().items()}
    for scope in ("all","same-role"):
        for panel in ("assigned","matched"):
            keys = [k for k,c in cells.items() if (panel=="assigned" or matched(c))
                    and (scope=="all" or clock[k[-1].split("/")[1]]==k[0])]
            for n in [0]+sorted({k[0] for k in keys}):
                subset = [k for k in keys if not n or k[0]==n]
                w = weights(subset,mass,clock)
                for a in ("historical",*experiment.MODES):
                    def avg(fn):
                        return fsum(w[k]*fn(cells[k][a],cells[k]["historical"]) for k in subset)
                    def total(v):
                        return v["elapsed"] if v["complete"] else 720.
                    rows = [cells[k][a] for k in subset]
                    def value(field):
                        return avg(lambda r,x:r[field]) if all(field in r for r in rows) else None
                    actions = Counter(v["decisions_live"][0]["selected"] for v in rows if
                                      v.get("width")==4 and v["decisions_live"])
                    yield dict(scope=scope,panel=panel,task=n,arm=a,rows=len(rows),
                               complete=sum(v["complete"] for v in rows),
                               aligned=sum(matched(cells[k]) for k in subset),
                               total_s=avg(lambda r,x:total(r)),vs_history=avg(lambda r,x:total(r)-total(x)),
                               wait=value("wait"),travel=value("travel"),shots=value("shots"),
                               calls=value("calls"),p=value("P"),adopted=value("used"),timely=value("timely"),
                               issued=sum(v.get("P",0) for v in rows),used=sum(v.get("used",0) for v in rows),
                               d4=actions["P"],d3=actions["P-D3"],d2=actions["P-D2"],
                               d1=actions["P-D1"],hold=actions["W"],cpu_ms=value("cpu_ms"))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    prefix = p.parse_args().out
    cells,time = review()
    report = list(score(cells))
    train.save(prefix,"EFFECTS",report)
    train.save(prefix,"WALL",time)
    for v in report:
        if v["scope"]=="all" and (not v["task"] or v["panel"]=="assigned"):
            print(v["panel"],v["task"],v["arm"],v["used"],round(v["total_s"],3),round(v["vs_history"],3))
