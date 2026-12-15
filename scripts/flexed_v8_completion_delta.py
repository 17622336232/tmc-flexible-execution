"""All paired positions, including timeouts and missing deliveries.

This is an arithmetic partition, not an attribution of the full difference
to planning. Positive seconds mean the FlexED flight was shorter. Equal-rate
estimates retain actual body actions. No missing measurement is imputed.
"""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from math import isclose
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_generalization import ARM
from scripts.flexed_v8_material_report import (
    PUBLIC,GROUPS,RELATION_PUBLIC,RELATION_GROUPS,TYPED_PUBLIC,STRUCTURED_GROUPS,
    SHARED_PUBLIC,EXECUTED_SHARED,RECEIPT_PUBLIC,RECEIPT_GROUPS,FORECAST_PUBLIC,FORECAST_GROUPS,
    RELEASE_PUBLIC,RELEASE_GROUPS,TRANSFER_PUBLIC,TRANSFER_GROUPS,public)

COHORTS=((PUBLIC,GROUPS,"material-01"),(RELATION_PUBLIC,RELATION_GROUPS,"relation-01"),
         (TYPED_PUBLIC,STRUCTURED_GROUPS,"typed-01"),(SHARED_PUBLIC,EXECUTED_SHARED,"shared-01"),
         (RECEIPT_PUBLIC,RECEIPT_GROUPS,"receipt-01"),
         (FORECAST_PUBLIC,FORECAST_GROUPS,"forecast-01"),
         (RELEASE_PUBLIC,RELEASE_GROUPS,"release-01"),
         (TRANSFER_PUBLIC,TRANSFER_GROUPS,"transfer-02"))


def difference(reference,flexed):
    if (reference["group"]!=flexed["group"] or reference["version"]!=flexed["version"]
            or reference["method"]=="flexed" or flexed["method"]!="flexed"):
        raise ValueError("Not a matched experiment")
    ok=lambda r:r["passed"]=="True"
    delta=lambda k:float(reference[k])-float(flexed[k])
    restricted=delta("restricted_s")
    pair=ok(reference) and ok(flexed)
    result=dict(group=flexed["group"],revision=flexed["version"],family=flexed["family"],
                reference=reference["method"],reference_ok=ok(reference),flexed_ok=ok(flexed),
                paired=pair,reference_restricted=reference["restricted_s"],
                flexed_restricted=flexed["restricted_s"],restricted_delta=round(restricted,6),
                reference_attempts=reference["dispatched"],flexed_attempts=flexed["dispatched"])
    # A failed call consumes real time and the full registered failure
    # penalty. We never give an incomplete mission a speed decomposition.
    breakdown=("call_count","per_call","overlap","flight","shutters","other",
               "without_setup","equal_3_5","equal_6","equal_9")
    if not pair:
        return dict(result,**{k:"" for k in breakdown})
    na,nb=(int(v["dispatched"]) for v in (reference,flexed))
    if not na or not nb:
        raise ValueError("Missing service")
    a,b=float(reference["service_s"])/na,float(flexed["service_s"])/nb
    # The bilinear identity A*na-B*nb uses both paths symmetrically.
    # Means can change because of payload, reasoning or server variation.
    values=((na-nb)*(a+b)/2,(a-b)*(na+nb)/2,-delta("overlap_s"),
            delta("flight_s"),delta("shutter_s"),delta("other_s"),delta("without_prep_s"),
            delta("fixed_3_5s"),delta("fixed_6s"),delta("fixed_9s"))
    if not (isclose(sum(values[:6]),restricted,abs_tol=.00002)
            and isclose(sum(values[:3]),delta("wait_s"),abs_tol=.00002)
            and isclose(values[6],restricted-delta("preparation_s"),abs_tol=.00002)):
        raise ValueError("Unallocated time")
    return dict(result,**{k:round(v,6) for k,v in zip(breakdown,values)})


def contrast(files):
    for file,groups,name in files:
        rows=public(file,groups,name)
        for n in groups:
            m={r["method"]:r for r in rows if r["group"]=="row-cross%02d"%n}
            if set(m)!=set(ARM):
                raise ValueError("Incomplete group")
            for model in ARM:
                if model!="flexed":
                    yield difference(m[model],m["flexed"])


def statistics(rows):
    for rival in ARM:
        pos=[r for r in rows if r["reference"]==rival]
        if not pos:
            continue
        pairs=[r for r in pos if r["paired"]]
        print(rival,len(pos),"matched",len(pairs),
              "passes",dict(Counter((r["reference_ok"],r["flexed_ok"]) for r in pos)),
              "restricted",round(mean(r["restricted_delta"] for r in pos),3))
        if pairs:
            print({k:round(mean(r[k] for r in pairs),3) for k in
                   ("restricted_delta","call_count","per_call","overlap","flight","shutters",
                    "other","without_setup","equal_3_5","equal_6","equal_9")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    p.add_argument("--cohort",choices=[r[-1] for r in COHORTS])
    args=p.parse_args()
    selected=[r for r in COHORTS if not args.cohort or r[-1]==args.cohort]
    data=list(contrast(selected))
    statistics(data)
    if args.table:
        with args.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
