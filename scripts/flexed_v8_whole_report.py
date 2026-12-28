"""From sealed whole-program interventions to complete, disaggregated scores."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from dataclasses import replace
from statistics import mean
from pathlib import Path
from scripts import flexed_v8_whole_effects as test
from scripts import flexed_v8_compression_report as checks
from scripts import flexed_v8_slot_controls as control
from scripts.flexed_v8_slot_series import sealed,identity,probe
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_integrated_report import compare,REVERSE
from scripts.flexed_v8_chronology import context,save
from scripts.flexed_v8_whole_effects import main,method,train,lab

PRICE=7.000537
SEQUENTIAL=("matched-original","matched-return","single-original","single-return")
MAIN=("flexed","prior","srdrone","typefly")
ABLATIONS=tuple(k for k in test.FLAGS if not k.startswith("single-"))


def test_cost(r):
    return r["elapsed"] if r["complete"] else 720.


def receipt_cost(r,fee=PRICE):
    """Post-hoc, no new judgement and never a change in an actual receipt."""
    if not r["complete"]:
        return 720.
    four=sum(g==list(probe.source.PREFIX) for g in r["observed"])
    return min(720.,test_cost(r)+four*fee) if r["calls"]+four<=14 else 720.


def penalty(profile,extra=PRICE):
    """Re-evaluate the same delivered training pairs, no hidden state."""
    def plus(p):
        if p.failure_high or p.upper+extra>=720:
            raise ValueError("Cost stress needs a separately simulated capped program")
        return replace(p,lower=p.lower+extra,upper=p.upper+extra)
    return replace(profile,gains=tuple((k,a,plus(b)) for k,a,b in profile.gains))


def paired(rows):
    # Diagnostic conditional on four independently confirmed assignments.
    cells=defaultdict(dict)
    for r in rows:
        if r["arm"] in SEQUENTIAL:
            cells[identity(r)[:-1]][r["arm"]]=r
    data=[]
    for pos,arms in cells.items():
        if set(arms)!=set(SEQUENTIAL) or not all(r["complete"] and r["matched"] for r in arms.values()):
            continue
        if len({tuple(sorted(q for g in r["observed"] for q in g)) for r in arms.values()})!=1:
            raise ValueError("Different terminal duties")
        data.extend(dict(r,arm="flexed" if r["arm"]==SEQUENTIAL[0] else r["arm"]) for r in arms.values())
    complete=[]
    for r in compare(data,modes=("flexed",*SEQUENTIAL[1:]),reverse=()):
        if r["clock"]=="all" and r["weight"]=="design":
            complete.append(dict(r,arm=SEQUENTIAL[0] if r["arm"]=="flexed" else r["arm"]))
    return complete


def panels():
    deployed,times=test.deployed()
    other=checks.sources(train.HOME)
    cohorts=[*deployed.values(),*other]
    for v in deployed.values():
        if not v["complete"]:
            continue
        issued(v)
        vote=v["initial"]
        if v["width"]>1 and (not vote.get("history_matched") or not vote["scores"]["survey"]["accepted"]
            or vote["scores"]["survey"]["risk_delta"]>0 or
            vote["scores"]["survey"]["gain_s"]<=.25 or vote["compute_s"]>.040):
            raise ValueError("Ineligible proposal")
    all_clocks=checks.compute(cohorts,methods=MAIN)
    alt,cost=sealed(test.BASE,list(test.tasks()),test.signature())
    for v in alt:
        if v["complete"]:
            issued(v)
    strong=[r for r in context(80)[1] if r["arm"] in REVERSE]
    main_grid=[v for v in cohorts if v["phase"] in lab.sim.PHASES]
    combined=main_grid+strong+[r for r in alt if r["arm"] in ABLATIONS]
    rows=[]
    for r in compare(combined,modes=MAIN+ABLATIONS,reverse=REVERSE):
        if r["weight"]=="design" and (r["clock"]=="all" or not r["task"]):
            subset=[v for v in combined if v["arm"]==r["arm"] and r["task"] in (0,v["task"])
                      and r["clock"] in ("all",v["phase"])]
            rows.append(dict(r,off_assignment=sum(not v.get("matched",True)for v in subset)))
    return all_clocks,rows,paired(alt),main_grid,times,cost


def fees(data):
    profiles=main.train.trained()[0]
    opt=dict(compute_ms=40,margin=.25,min_rows=4)
    store=defaultdict(dict)
    for v in data:
        store[identity(v)[:-1]][v["arm"]]=v
    revalued=[]
    for key,cell in store.items():
        actual=cell["flexed"]
        q=actual["initial"]
        matched=q.get("signature") in profiles
        first=method.vote(penalty(profiles[q["signature"]]),q["signature"],opt,instrument=method.INSTRUMENT
                   )["selected"] if matched else "stream"
        for mode,ref in list(cell.items())+[("aware",actual if first=="survey" else cell["prior"])]:
            if ref["complete"] and ref["calls"]+(ref["width"]==4 if "width" in ref else
                                                 ref["first_width"]==4)>14:
                raise ValueError("A verification would exceed the cap")
            fee=receipt_cost(ref)
            revalued.append(dict(ref,elapsed=fee,arm=mode))
    for r in compare(revalued,modes=MAIN+("aware",),reverse=()):
        if r["weight"]=="design" and r["clock"]=="all":
            yield {k:r[k] for k in ("task","arm","rows","total_s","primary_groups")}


def report(prefix):
    basic,ablation,matched,rows,times,cost=panels()
    for v in ablation:
        if v["task"]==0 and v["clock"]=="all":
            print(v["arm"],round(v["total_s"],3),v["off_assignment"],v["clipped"])
    save(prefix,"RESULTS",basic)
    save(prefix,"ABLATION",ablation)
    save(prefix,"FACTORIAL",matched)
    save(prefix,"SURCHARGE",list(fees(rows)))
    save(prefix,"WALL",times+cost)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    report(p.parse_args().out)
