"""Mask every target write and check a service-transfer assumption on held-out layouts.

No online or blind results are used. Each field excludes its entire set
of layouts from the calibration pool. Report uncovered as well as covered
cells. Grouped tests and historical camera sources are kept separate.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

from research.flexed_v8.conditional_choice import post_write
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from research.flexed_v8.submission_cost import mean_credit,setup_ceiling
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_protocol import WRITES,WRITE_HASH,OLDER,OLDER_HASH


def folds():
    if digest(WRITES)!=WRITE_HASH or digest(OLDER)!=OLDER_HASH:
        raise ValueError("Changed exposure pool")
    pool=read(WRITES)
    checks=[("newer",pool),("legacy",read(OLDER))]
    for source,history in checks:
        fields=sorted({r["field"] for r in history if r["n"]==1})
        for field in fields:
            targets=[r for r in history if r["n"]==1 and r["field"]==field]
            excluded={r["block"] for r in targets}
            upper=setup_ceiling([r for r in pool if r["block"] not in excluded],4)
            observed=defaultdict(list)
            for r in targets:
                if r["status"]=="complete" and post_write(r) is not None:
                    observed[r["block"]].append(r)
            for subset in [*sorted(observed),"pooled"]:
                rows=observed[subset] if subset!="pooled" else sum(observed.values(),[])
                for leg in (1.,2.,3.,4.,6.):
                    forecast=mean_credit([r["duration"] for r in rows],leg,upper)
                    actual=mean(min(leg,post_write(r)) for r in rows)
                    yield dict(source=source,field=field,excluded=len(excluded),held=subset,leg=leg,
                               support=upper,readings=len(rows),estimate=forecast,observed=actual,
                               setup=mean(r["write_s"] for r in rows),
                               violation=forecast>actual+1e-9)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("file",type=Path)
    args=ap.parse_args()
    rows=list(folds())
    write(args.file,rows)
    print(Counter((r["source"],r["held"]=="pooled",r["violation"]) for r in rows))
    for r in rows:
        if r["held"]=="pooled" and r["leg"]==4:
            print(r["source"],r["field"],r["readings"],r["support"],
                  "lower",round(r["estimate"],3),"actual",round(r["observed"],3))
