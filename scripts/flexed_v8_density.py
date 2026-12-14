"""Complete-task accounting after a change in the incidence of conditional work.

No transferred service duration is an observed mission time. When the same
questions occur in another order the exercise aligns by identity, not index.
This assumes compatible return quality and makes no extra actions available.
"""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data,compare
from scripts.flexed_v8_mobile_clocks import model,transfer
from scripts.flexed_v8_mobile_integrity import timing_and_adoption
from scripts.flexed_v8_pressure_flights import records


def analyze(ep,cfg):
    summary=audit(ep,cfg)
    g=read(ep/"grade.json")
    attachments=timing_and_adoption(ep,cfg,g)
    q=lines(ep/"private/robot/model_calls.jsonl")
    log=lines(ep/"private/robot/scheduler.jsonl")
    jobs,body,_=clock_data(ep)
    plan=read(ep/"result.json")
    started=plan["started"]
    t=started
    gaps=[]
    for a,b,kind,label in sorted(jobs+body):
        if a>t:
            gaps.append(dict(before=label,kind=kind,elapsed=a-t))
        t=max(t,b)
    gaps.append(dict(before="end",kind="report",elapsed=started+plan["elapsed"]-t))
    if abs(sum(x["elapsed"] for x in gaps)-summary["other_s"])>.001:
        raise ValueError("Unresolved time")
    preparation=sum(sum(x.get("preparation_seconds",{}).values()) for x in q)
    if preparation>summary["other_s"]+.01:
        raise ValueError("Preparation was concurrent; separate this case")
    data=[]
    for i,call in enumerate(q,1):
        outcome=call.get("output") or {}
        step=next((e for e in log if e["event"]=="receipt" and e["call"]==i),{})
        grant=next((e for e in log if e["event"]=="work-update" and e["call"]==i),{})
        service=jobs[i-1]
        a,b=service[:2]
        live=sum(max(0.,min(b,u)-max(a,l)) for l,u,*_ in body)
        data.append(dict(index=i,accepted=step.get("accepted",[]),remaining=step.get("remaining"),
              goal=(outcome.get("action") or {}).get("goal"),work=outcome.get("work"),
              on_order=grant.get("on_order"),on_owed=grant.get("on_owed"),
              posted=any(v["event"]=="postponed" and v.get("step")==i for v in log),
              start=a-started,end=b-started,armed=call.get("preparation_seconds"),
              seconds=b-a,overlap_s=live,block_s=b-a-live))
    if abs(sum(x["block_s"] for x in data)-g["wait_s"])>.001:
        raise ValueError("Incorrect marginal service accounting")
    home=sum(b-a for a,b,mode,k in body if k=="H" or k.startswith("home-leg-"))
    move_home=sum(b-a for a,b,mode,k in body if mode=="move" and (k=="H" or k.startswith("home-leg-")))
    detail=[k for a,b,kind,k in body if kind=="move" and k.startswith("D")]
    fields=[k for k in g["evidence"] if k.startswith("D")]
    return dict(name=ep.name,metrics={k:v for k,v in summary.items() if k not in ("choices","jobs")},
                calls=data,other=gaps,prepared=preparation,home_with_photos_s=home,
                return_s=move_home,closeups=detail,delivered_numbers=fields,
                scheduling_ms=sum(attachments["decision_ms"]),proof=digest(ep/"digests.json"))


def swap(a,b,arm_a,arm_b):
    """Only match equal question identities, including any initial service."""
    pair=dict(names=[a["name"],b["name"]])
    if not a["metrics"]["passed"] or not b["metrics"]["passed"]:
        return dict(pair,supported=False,why="retained-failure")
    if (set(arm_a["durations"])!=set(arm_b["durations"]) or any(
            None in trace["roles"].values() or len(trace["durations"])!=len(trace["roles"])
            for trace in (arm_a,arm_b))):
        return dict(pair,supported=False,why="different-questions")
    revisions=[]
    for donor in (arm_a,arm_b):
        costs=[transfer(r,donor["durations"]) for r in (arm_a,arm_b)]
        revisions.append(dict(donor=donor["name"],first=costs[0]["seconds"],second=costs[1]["seconds"],
                              difference=costs[1]["seconds"]-costs[0]["seconds"],
                              cap=any(v["capped"] for v in costs)))
    common=0
    for x,y in zip(a["calls"],b["calls"]):
        if any(x[k]!=y[k] for k in ("goal","work","on_owed","on_order","posted","remaining","accepted")):
            break
        common+=1
    return dict(pair,supported=True,matching_directives=common,
            same_route=a["metrics"]["route"]==b["metrics"]["route"],
            actual=b["metrics"]["elapsed_s"]-a["metrics"]["elapsed_s"],
            excluding_setup=(b["metrics"]["elapsed_s"]-b["prepared"])-(a["metrics"]["elapsed_s"]-a["prepared"]),
            swap=revisions)


def study(label):
    report=[]
    clocks=[]
    for ep,cfg in records([label]):
        report.append(analyze(ep,cfg))
        clocks.append(model(ep,cfg))
    return dict(arms=report,
        comparisons=compare([r["metrics"] for r in report]),
        swaps=[swap(report[i],report[j],clocks[i],clocks[j]) for i,j in combinations(range(len(report)),2)],
        purpose="Development stress, all attempts. Role-aligned sensitivities do not change measured times.",
        program=digest(Path(__file__)),registration=digest(BASE/label/"registration.json"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    v=study(args.group)
    write(args.out,v)
    for r in v["arms"]:
        a=r["metrics"]
        print(r["name"],a["passed"],a["dispatched"],
              *[round(a[k],3) for k in ("elapsed_s","body_s","wait_s","other_s")],
              round(r["return_s"],3),r["closeups"])
