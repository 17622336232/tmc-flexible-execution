"""Finite paired comparisons of the two separate development batches.

No inference from leave-one-layout checks. A change of sign indicates
dependence on one observation, not an invitation to remove the case.
"""
from argparse import ArgumentParser
from statistics import mean,median
from pathlib import Path
from scripts.flexed_v8_field_protocol import SOURCES,GROUPS,ARM
from scripts.flexed_v8_joint_report import verify,METRICS
from scripts.flexed_v8_field_report import public,PUBLIC
from scripts.flexed_v8_cohort_report import save_table


def group(rows):
    book={}
    for r in rows:
        key=int(r["group"][-2:])
        if r["method"] in book.setdefault(key,{}):
            raise ValueError("Duplicate position")
        book[key][r["method"]]=r
    if any(set(p)!=set(ARM) for p in book.values()):
        raise ValueError("All four arms required")
    return book


def subset(pairs,ref,kind):
    if kind=="all":
        return pairs
    if kind=="both":
        keys=(ref,"flexed")
    elif kind=="four":
        keys=ARM
    else:
        raise ValueError("Unrecognized comparison")
    return [g for g in pairs if all(g[k]["passed"]=="True" for k in keys)]


def compare(book,ref,kind):
    pairs=subset(list(book.values()),ref,kind)
    if len(pairs)<2:
        raise ValueError("Leave-one check needs multiple positions")
    def values(k,col):
        return [float(g[k][col]) for g in pairs]
    def gap(col):
        return [a-b for a,b in zip(values(ref,col),values("flexed",col))]
    def fraction(seq):
        return 100*(1-sum(float(g["flexed"]["restricted_s"]) for g in seq)/
                     sum(float(g[ref]["restricted_s"]) for g in seq))
    leave=[fraction(pairs[:i]+pairs[i+1:]) for i in range(len(pairs))]
    diff=gap("restricted_s")
    return dict(phase=min(book),reference=ref,scope=kind,positions=len(pairs),
                ref_s=mean(values(ref,"restricted_s")),flexed_s=mean(values("flexed","restricted_s")),
                benefit_pct=fraction(pairs),median_s=median(diff),min_leave_pct=min(leave),
                max_leave_pct=max(leave),blocked_gain_s=mean(gap("wait_s")),
                flight_gain_s=mean(gap("flight_s")),calls_avoided=mean(gap("dispatched")),
                faster=sum(v>1e-5 for v in diff),slower=sum(v< -1e-5 for v in diff),
                at_least_20=sum(0.8*float(g[ref]["restricted_s"])>=float(g["flexed"]["restricted_s"])
                                for g in pairs),
                six_second_gain_s=mean(gap("fixed_6s")))


def contrasts():
    for records in (verify(METRICS,SOURCES),public(PUBLIC,GROUPS)):
        book=group(records)
        for ref in ARM[:-1]:
            for kind in ("all","both","four"):
                d=compare(book,ref,kind)
                yield {k:(round(v,6) if type(v) is float else v) for k,v in d.items()}


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    p.add_argument("--verify",action="store_true")
    arg=p.parse_args()
    data=list(contrasts())
    if arg.table:
        save_table(arg.table,data)
    if arg.verify:
        from csv import DictReader
        with Path("docs/FLEXED_V8_FIELD_SENSITIVITY.csv").open(encoding="utf-8") as f:
            if list(DictReader(f))!=[{k:str(v) for k,v in r.items()} for r in data]:
                raise ValueError("Paired checks changed")
    for x in data:
        if x["scope"]=="both":
            print(x["phase"],x["reference"],x["positions"],x["faster"],x["benefit_pct"],
                  x["min_leave_pct"],x["max_leave_pct"],x["six_second_gain_s"])
