"""Matched substitution of changed template strata only. Not new natural data."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path
from scripts import flexed_v8_catalog_report as report
from scripts import flexed_v8_template_trial as trial
from scripts.flexed_v8_catalog_trial import identity, sealed, train, register, NORMAL
from scripts.flexed_v8_shift_report import inspect


@lru_cache(None)
def revised():
    base,_,_ = report.verify()
    rows,timing = sealed(trial.TARGET,list(trial.tasks()),trial.signature())
    assigned = {identity(v):v for v in rows}
    expected = [identity(v) for v in base if v["task"] in trial.changes() and v["arm"]!=NORMAL]
    if len(assigned)!=len(rows) or Counter(assigned.keys())!=Counter(expected):
        raise ValueError("Different matched scope")
    sheets = trial.bank.extended()[0]
    for mode,table in register()[80].items():
        if sheets[mode].items[:len(table.items)]!=table.items or table.observed!=sheets[mode].observed:
            raise ValueError("Intervention changed the original price bank")
    composite = [assigned.get(identity(v),v) for v in base]
    checks = report.audit(composite,{80:sheets,87:register()[87]})
    for v in checks:
        v["reused"] = v["cut"]==87 or v["task"] not in trial.changes()
    return composite,checks,timing


def effect(data):
    reference = inspect()[0]
    revised = list(report.cohorts(data,reference))
    base = report.verify()[0]
    earlier = {(v["comparison"],v["scope"],v["task"],v["history"]):v
               for v in report.cohorts(base,reference) if v["arm"]=="flexed"}
    differences = []
    for v in revised:
        if v["arm"]!="flexed":
            continue
        old = earlier[v["comparison"],v["scope"],v["task"],v["history"]]
        if old["rows"]!=v["rows"]:
            raise ValueError("Lost comparison arm")
        differences.append({**{k:v[k] for k in ("comparison","scope","task","history","rows")},
                        "previous":old["total_s"],"revised":v["total_s"],
                        "saved":old["total_s"]-v["total_s"],
                        "delta_wait":old["wait"]-v["wait"] if None not in (old["wait"],v["wait"]) else None,
                        "previous_groups":old["grouped"],"revised_groups":v["grouped"]})
    return revised,differences


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    dest = p.parse_args().dest
    values,coverage,seconds = revised()
    scores,action = effect(values)
    for row in action:
        if row["scope"]=="all" and (not row["task"] or row["task"] in trial.changes()
                and row["comparison"]=="fixed" and row["history"]=="base"):
            print(row["task"],row["comparison"],row["history"],round(row["previous"],3),
                  round(row["revised"],3))
    for key,rows in (("COVERAGE",coverage),("RESULTS",scores),("CHANGE",action),("WALL",seconds)):
        train.save(dest,key,rows)
