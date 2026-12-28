"""Reconcile sealed sensitivity trials against the original working clock."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from scripts import flexed_v8_slot_series as series
from scripts.flexed_v8_slot_series import probe,first,identity
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_integrated_report import compare, controls
from scripts.flexed_v8_chronology import context
from scripts.flexed_v8_compare_checks import issued


def references(path):
    meta,=first.lines(Path(str(path)+".times"))
    if meta["sha"]!=first.digest(path) or meta["build"]!=series.build():
        raise ValueError("Unmatched ordinary comparator")
    feel=[r for r in first.lines(path) if r["cutoff"]==80 and r["variant"]=="independent"]
    peers=[r for r in context(80)[1] if r["arm"] in probe.METHODS[1:]]
    result=[r for r in feel+peers if r["phase"]=="ordinary"]
    if Counter(map(identity,result))!=Counter(p+("ordinary",m) for p in probe.positions() for m in probe.METHODS):
        raise ValueError("Missing ordinary comparator")
    return result


def validate(rows,jobs):
    if [identity(v) for v in rows]!=jobs or len(set(jobs))!=len(jobs):
        raise ValueError("Different experimental positions")
    groups=defaultdict(list)
    for v in rows:
        phase=v["phase"]
        if v["actual_requests"]:
            raise ValueError("External request")
        if not v["complete"]:
            continue
        ticks=v["clock_receipts"]
        if ([t[0] for t in ticks]!=v["observed"] or len(ticks)+1!=v["calls"]
            or abs(6+sum(t[1] for t in ticks)-v["overlap"]-v["wait"]-v.get("cpu_hidden_ms",0)/1000)>2e-5):
            raise ValueError("Inconsistent service")
        for i,(group,d,u,h) in enumerate(ticks):
            expected=probe.clock(phase,v["task"],group,[e[0] for e in ticks[:i]])
            if expected!=(d,u,h):
                raise ValueError("Different clock or pressure")
        if v["arm"]=="flexed":
            issued(v)
            if not v.get("clipped"):
                # Include every task, and compare all clock treatments
                # before any write time or semantic answer becomes visible.
                groups[v["task"]].append(tuple(v["observed"][0]))
    if not groups or any(len(set(g))!=1 for g in groups.values()):
        raise ValueError("Future-dependent initial decision")
    return groups


def sets(rows):
    for p in dict.fromkeys(v["phase"]for v in rows):
        yield p,[v for v in rows if v["phase"]==p]


def as_transfer(groups):
    before=False
    for g in groups:
        if g[0].startswith("D"):
            before=True
        if g[0].startswith("S") and before:
            return True
    return False


def panel(rows,methods):
    for name,group in sets(rows):
        # Clock observations are adjunct diagnostics, not one new
        # independent task each. Never average empirical and stress cells.
        for r in compare(group,modes=methods,reverse=()):
            if r["weight"]!="design" or r["clock"]!="all":
                continue
            subset=[v for v in group if v["arm"]==r["arm"] and r["task"] in (0,v["task"])]
            yield dict(r,clock=name,triggers=sum(x.get("triggers",0) for x in subset),
                       interleaved=sum(as_transfer(v.get("observed",())) for v in subset),
                       failures=sum(not v["complete"] for v in subset))


def report(path,out):
    jobs=list(probe.tasks())
    original=path.with_name(path.stem+"-launcher.py")
    tag=series.signature(archived_launcher=original if original.exists() else None)
    a,wall=series.sealed(path,jobs,tag)
    programs=validate(a,jobs)
    checks=list(controls(a,schedule=lambda:jobs,treatments={"flexed":{}}))
    if not checks or any(x["without_overrun"]!=1 for x in checks) or len(programs)!=7:
        raise ValueError("Invalid information set")
    ordinary=references(first.HOME/"chronology01.jsonl")
    results=list(panel(ordinary+a,probe.METHODS))
    for key,items in probe.source.audit()[1].items():
        save(out,key,items)
    save(out,"RESULTS",results)
    save(out,"WALL",wall)
    save(out,"CHECKS",checks)
    for row in results:
        if row["task"]==0:
            print(row["clock"],row["arm"],row["rows"],row["failures"],round(row["total_s"],3))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    report(args.path,args.output)
