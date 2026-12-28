"""Real-role support in a controlled sensor, with failure and cost breakpoints."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from scripts import flexed_v8_role_support as gate
from scripts import flexed_v8_ordinal_report as fair
from scripts.flexed_v8_integrated_report import compare
from scripts.flexed_v8_slot_series import sealed, identity
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_whole_report import PRICE, receipt_cost


def breakpoint(reference, opponent, cap=720.):
    if not 0<=min(reference,opponent)<=max(reference,opponent)<=cap:
        raise ValueError("Invalid mission horizon")
    return max(0.,(opponent-reference)/(cap-reference)) if reference<cap else 0.


@lru_cache(None)
def checked():
    rows,wall = sealed(gate.TARGET,list(gate.tasks()),gate.signature())
    plans = defaultdict(set)
    for r in rows:
        cut = int(r["arm"].split("-")[-1])
        sheet = gate.compile_at(cut)[0]
        if r["input_history"]!=sheet.observed or r["actual_requests"]:
            raise ValueError("Unmatched history")
        if not r["complete"]:
            continue
        issued(r)
        if cut==80 and not gate.measured.same(r):
            raise ValueError("Mismatched sensor workload")
        q = r["initial"]
        if q["why"]!="calculation-limit":
            plans[cut,r["task"]].add((tuple(r["observed"][0]),tuple(q.get("return_order",()))))
        if q.get("changed"):
            estimate = [x for x in sheet.items if x.profile.contract==q["signature"]]
            if (len(estimate)!=1 or q["training_source"]!=sheet.observed or not q["historical"]
                    or q["compute_s"]>=.04 or not q["scores"]["survey"]["accepted"]
                    or not all(q[g]["ok"] for g in gate.prepared.guard.GUARDS)
                    or q["scores"]["survey"]["risk_delta"]>0 or
                    q["scores"]["survey"]["gain_s"]<=.25):
                raise ValueError("Missing evidence or risk veto")
    if len(plans)!=9 or any(len(v)!=1 for v in plans.values()):
        raise ValueError("Unknown future influenced selection")
    return rows,wall


def pressure(records):
    index = {(x["scope"],x["task"],x["arm"]):x for x in records}
    for (scope,n,a),r in sorted(index.items()):
        if a not in ("flexed","ideal"):
            continue
        for peer in ("srdrone","typefly"):
            other = index[scope,n,peer]
            gap = other["total_s"]-r["total_s"]
            yield dict(scope=scope,task=n,controller=a,peer=peer,headroom_s=gap,
                       tie_extra_failure_pct=100*breakpoint(r["total_s"],other["total_s"]),
                       with_extra_one_pct=.99*r["total_s"]+.01*720,
                       ahead_after_extra_one_pct=gap>.01*(720-r["total_s"]))


def simulations():
    rows,wall = checked()
    original = fair.verified()[0]
    early = {identity(v)[:-1]:v for v in rows if v["arm"]=="shape-80"}
    if set(original)!=set(early):
        raise ValueError("Lost comparison")
    revised = {k:dict(v,flexed=early[k]) for k,v in original.items()}
    curves = list(fair.score(revised))
    curves += [dict(r,arm="ideal") for r in fair.score(original) if r["arm"]=="flexed"]
    extra = []
    for group,values in (("ideal",original),("limited",revised)):
        # Apply the same one-extra-call exposure to all four-image users.
        if any(v["calls"]+sum(g==list(gate.past.PREFIX) for g in v["observed"])>14 or
               v["elapsed"]+PRICE>=720 for c in values.values() for v in c.values() if v["complete"]):
            raise ValueError("New terminal simulation required")
        projected = {k:{a:dict(v,elapsed=receipt_cost(v)) for a,v in cell.items()}
                     for k,cell in values.items()}
        for r in fair.score(projected):
            if r["scope"]=="all":
                extra.append(dict(sensor=group,task=r["task"],arm=r["arm"],rows=r["rows"],
                                  total_s=r["total_s"],added_per_group_s=PRICE))
    later = [dict(r,arm="flexed") for r in rows if r["arm"]=="shape-87"]
    peers = [r for r in gate.context(87)[1] if r["arm"] in ("srdrone","typefly","prior")]
    m = ("flexed","srdrone","typefly","prior")
    cohort = [r for r in compare(later+peers,modes=m,reverse=())
              if r["weight"]=="design" and r["clock"]=="all"]
    audit = [r for cut in (80,87) for r in gate.compile_at(cut)[1]]
    return dict(ADMISSION=audit,RESULTS=curves,NEXT=cohort,STRESS=extra,
                RISK=list(pressure(curves)),WALL=wall)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    prefix = p.parse_args().out
    tables = simulations()
    for tag,values in tables.items():
        gate.train.save(prefix,tag,values)
    for r in tables["RESULTS"]+tables["NEXT"]:
        if r.get("scope","all")=="all" and (r["arm"]=="flexed" or not r["task"]):
            print(r["task"],r["arm"],r["rows"],round(r["total_s"],3),round(r["wait"],3))
