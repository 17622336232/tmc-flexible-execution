"""Reconcile single-switch experiments without re-running earlier decisions."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from math import isclose
from scripts.flexed_v8_factor_clocks import EXTRA
from scripts.flexed_v8_factor_supplement import extra
from scripts.flexed_v8_factors import FACTORS,reference,agenda,identity,digest,lines,save
from scripts.flexed_v8_integrated import filled
from scripts.flexed_v8_integrated_report import controls,compare

INTERVENTIONS=("flexed",*FACTORS)
SAME=("legs","shots","calls","observed","P","G","pending_actions","used","timely","reviewed")


def changed(pair,keys):
    a,b=pair
    return any(a.get(k)!=b.get(k) for k in keys)


def paired(primary,arms):
    anchors={identity(r)[:-1]:r for r in primary if r["arm"]=="flexed"}
    if len(anchors)!=490:
        raise ValueError("Incorrect set of reference decisions")
    signature=defaultdict(set)
    by=defaultdict(list)
    for r in list(anchors.values())+arms:
        a=r["arm"]
        ref=anchors[identity(r)[:-1]]
        if not r["complete"] or not ref["complete"]:
            raise ValueError("Cannot certify a successful paired comparison")
        if (r["observed"][0]!=ref["observed"][0] or r["measurement"].get("first_s")
                          !=ref["measurement"].get("first_s")):
            raise ValueError("Different first question or available signal")
        trail=[]
        for d in r["decisions_live"]:
            k=(r["phase"],r["task"],a,tuple(trail),d["step"],d["stage"],d["at"],
                    tuple(sorted(d["seen"].items())),tuple(d["group"]))
            signature[k].add((d["selected"],d["delay"]))
            if a in ("immediate","both") and d["selected"].startswith("G-defer"):
                raise ValueError("Pending postponement remained")
            trail.append((d["at"],d["selected"]))
        if a=="immediate" and r["task"] in (81,87) and changed((ref,r),SAME):
            raise ValueError("Negative control changed")
        for n in (0,r["task"]):
            by[a,n].append((ref,r))
    for (a,n),units in by.items():
        checks=[v for k,v in signature.items() if (not n or n==k[1]) and k[2]==a]
        if any(len(x)>1 for x in checks):
            raise ValueError("Inconsistent decisions at equal observed prefixes")
        def count(*cols):
            return sum(changed(u,cols) for u in units)
        yield dict(arm=a,task=n,rows=len(units),identical_entry=len(units),prefixes=len(checks),
                 conflicts=sum(len(x)>1 for x in checks),affected=count(*SAME),legs=count("legs"),
                 asks=count("observed"),adopted=count("used"),departures=count("pending_actions"),
                 releases=sum(r["measurement"].get("deferred",0) for _,r in units),
                 delayed=sum(any(d["selected"].startswith("G-defer") for d in r["decisions_live"])
                           for _,r in units),missing=sum(r["missing"] for _,r in units),
                 thin=sum(r["thin"] for _,r in units))


def corrected(row,existing,current,*,free_return=False):
    """These two legs were serialized *after* receiving the relevant answer."""
    if not (row.get("missing") or row.get("thin")):
        return row
    r=row
    if r["task"]!=84 or r["missing"]+r["thin"]!=1:
        raise ValueError("Unexpected motion support")
    if r["missing"]:
        if (r["legs"]!="S2 S1 S3 D1 H".split() or r["pending_actions"]!=["S1","S3"] or
            r["observed"]!=[["S2"],["S1"],["D1"]] or r["arm"]!="forward-first" or
            not r["decisions_live"][-1]["seen"].get("S1") or r["decisions_live"][-1]["selected"]!="W"):
            raise ValueError("Unverified post-receipt visit")
        edge=("S3","D1")
    else:
        if (r["legs"]!="S2 D2 S1 H".split() or r["pending_actions"]!=["D2","S1"] or
            r["observed"]!=[["S2"],["D2"]] or r["arm"] not in ("no-history","local-first")):
            raise ValueError("Unverified terminal visit")
        edge=("S1","H")
    if edge[1] in r["pending_actions"]:
        raise ValueError("Cannot replace a concurrent leg")
    other=sum(existing[(a,b)] for a,b in zip(["H"]+r["legs"],r["legs"]) if (a,b)!=edge)
    old=r["travel"]-other
    if not (old>0 and (r["missing"] or isclose(old,existing[edge],abs_tol=1.e-6))):
        raise ValueError("Unexpected leg or concurrent motion")
    new=0. if free_return and r["thin"] else current[edge]
    delta=new-old
    if not 0<r["elapsed"]+delta<720 or not 0<r["travel"]+delta<240:
        raise ValueError("Different expiration behaviour")
    return dict(r,elapsed=r["elapsed"]+delta,travel=r["travel"]+delta,thin=0,missing=0,
            estimate_s=old,measured_s=new,edge=" ".join(edge))


def deliver(grid,other,prefix):
    base=reference(grid)
    if digest(other)!=EXTRA:
        raise ValueError("Changed secondary results")
    new=lines(other)
    checks=list(controls(base))+list(controls(new,schedule=agenda,treatments=INTERVENTIONS))
    if any(q["without_overrun"]>1 for q in checks):
        raise ValueError("Different initial action")
    witnesses=list(paired(base,new))
    if sum(x["rows"] for x in witnesses if x["arm"]=="immediate" and x["task"] in (81,87))!=150:
        raise ValueError("Incomplete negative controls")
    existing={(r["source"],r["target"]):r["median_s"] for r in filled()[1]
                  if r["scene"]=="campus" and r["kind"]=="move"}
    instrument=extra()
    measured={(r["source"],r["target"]):r["median_s"] for r in instrument}
    def summaries(x,y):
        first=list(compare(x))
        second=list(compare([r for r in x if r["arm"]=="flexed"]+y,modes=INTERVENTIONS,
                            reverse=(),treatments=INTERVENTIONS))
        return first,second
    def revise(free=False):
        def update(rows):
            return [corrected(r,existing,measured,free_return=free) for r in rows]
        return update(base),update(new)
    x,y=revise()
    fixes=Counter(r["arm"] for r in x+y if "edge" in r)
    if fixes!=Counter({"no-history":4,"local-first":4,"forward-first":16}):
        raise ValueError("Unexpected number of changes")
    for r in x+y:
        if r.get("missing") or r.get("thin"):
            raise ValueError("Unsupported clocks")
    def totals(data):
        for row in data[0]+data[1]:
            if row["weight"]=="design" and not row["task"] and row["clock"]=="all":
                yield row
    normal=summaries(x,y)
    restricted=summaries([r for r in base if r["task"]!=84],[r for r in new if r["task"]!=84])
    lost={r["arm"]:r for r in totals(summaries(*revise(True)))}
    source={r["arm"]:r for r in totals(summaries(base,new))}
    stress=[]
    for a,count in fixes.items():
        fixed,=set((r["edge"],round(r["estimate_s"],6),r["measured_s"])
                    for r in x+y if r["arm"]==a and "edge" in r)
        row=next(r for r in totals(normal) if r["arm"]==a)
        stress.append(dict(arm=a,edge=fixed[0],original_s=fixed[1],independent_s=fixed[2],
            affected=count,preliminary_total_s=source[a]["total_s"],total_s=row["total_s"],
            free_return_s=lost[a]["total_s"],advantage_s=row["savings"],
            free_advantage_s=lost[a]["savings"]))
    def overview():
        for level,pair in (("initial",summaries(base,new)),("supplement",normal),("six",restricted)):
            for r in pair[0]+[v for v in pair[1] if v["arm"]!="flexed"]:
                if not r["task"]:
                    yield dict(panel=level,**r)
    for name,data in (("INTEGRATED",normal[0]),("FACTORS",normal[1]),("WITNESS",witnesses),
                      ("MOTION",instrument),("STRESS",stress),("OVERVIEW",overview())):
        save(prefix,name,data)
    for r in totals(normal):
        print(r["arm"],round(r["total_s"],4),round(r["savings"],4),r["delivered"],r["rows"])
    return normal


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("grid",type=Path)
    p.add_argument("other",type=Path)
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    deliver(a.grid,a.other,a.prefix)
