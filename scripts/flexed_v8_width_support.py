"""One-layout influence on the actual width decision and the cost of non-delivery.

Never used for the first-answer protocol or to change its failed gate.
Use the earlier *complete* ordinary offers for all leave-one-out tests.
Evaluate a new first answer only if its own semantic fields are complete.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from research.flexed_v8.panel_timing import typed,service_span,valid_shape
from scripts.flexed_v8_choice_history import (HISTORY,SOURCES,GROUPS,ROLES,study,entry,controls,
           snapshots,prior,masks,Calendar,replay,save_table)
from scripts.flexed_v8_choice_gate import DEPLOY
from scripts.flexed_v8_choice_closeout import archived
from scripts.flexed_v8_connector_clocks import panel,archive,independent,verified,overlaid


def calibrated():
    old=overlaid(list(archive()),list(independent(verified())),"backfill")
    return overlaid(old,panel(),"backfill")


def spend(rows,span):
    """Equal weight per paired layout, no credit for an incomplete reference.

    This is the break-even price *after* the initial unsuccessful response.
    It is not an assumption that a later measurement can always be taken.
    """
    cases=[]
    for row in rows:
        direct=[s for s in row["each"] if typed(s)]
        grouped=[s for s in row["together"] if typed(s)]
        if not direct or not grouped:
            continue
        if (row["disagreement"] or any(len(s["duration"])!=1 for s in grouped)
                or any(s["status"]=="complete" and not valid_shape(s,4,48.) for s in direct)):
            raise ValueError("Incomparable job support")
        gain=mean(service_span(x,[span]*3)-sum(y["duration"]) if x["status"]=="complete" else 0.
                  for x in direct for y in grouped)
        cases.append((gain,mean(float(y["status"]!="complete") for y in grouped)))
    if not cases:
        return dict(layouts=0,raw_s="",unresolved="",break_even_s="")
    d=mean(x for x,y in cases)
    q=mean(y for x,y in cases)
    return dict(layouts=len(cases),raw_s=round(d,6),unresolved=round(q,6),
                break_even_s=round((d-.29)/q,6) if q else "")


def costs(history):
    for field in ROLES:
        rows=[s for s in history["series"] if s["field"]==field]
        for span in (2.,4.,6.):
            yield dict(field=field,leg_s=span,**spend(rows,span))


def one(n,hist,clocks,offer):
    cfg=study(n)
    requests=[]
    cal=Calendar(clocks,cfg["transfer"]["scene"])
    def observe(events,camera):
        requests.extend(e for e in events if e.get("stage")=="grouping")
    # The initial choice precedes the first observation. Only inspect
    # this choice, not a task score on the arbitrary legal continuation.
    src=SOURCES[GROUPS.index(n)]
    result=replay(n,next(iter(masks(src))),"ordinary","frozen-flexed",offer,
                  prior(src,hist),cal,experiment=DEPLOY,watch=observe)
    q,=requests
    if q["selected"]!=("together" if result["first_width"]==4 else "each"):
        raise ValueError("Did not execute the chosen query")
    return dict(preferred=q["preferred"],issued=q["selected"],why=q["why"],
                matched=q.get("blocks",""),rejected_groups=q.get("unresolved_group",""),
                changed=q.get("changed",False),expired=q["compute_s"]>=.04)


def latest(history,clocks,replies,checks):
    ids=HISTORY+SOURCES+GROUPS
    for n,item in zip(GROUPS,checks):
        assert n==item["group"]
        old=entry(n,"flexed",protocol=study)
        field=controls(study(n))["inspection"].name("S1")
        rows=[row for row in history["series"] if row["field"]==field]
        cases=[None]+([] if getattr(controls(study(n))["inspection"],"single_target",False)
                      else [v["block"] for v in rows])
        for omitted in cases:
            restricted=dict(history,series=[v for v in history["series"] if v["block"]!=omitted])
            label=ids[int(omitted.split("-")[1])] if omitted else "none"
            yield dict(group=n,program="earlier",omitted=label,**one(n,restricted,clocks,old))
        if item["delegated"] and item["typed_fields_complete"] and item["predicate"]:
            info=one(n,history,clocks,replies[n])
        else:
            info=dict(preferred=item["read"],issued="",why="incomplete-offer",matched="",
                      rejected_groups="",changed=False,expired=False)
        yield dict(group=n,program="interface",omitted="none",**info)


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("prefix",type=Path)
    opt=a.parse_args()
    bank=dict(snapshots())["before-new"]
    programs,checks=archived()
    save_table(Path(str(opt.prefix)+"_COST.csv"),list(costs(bank)))
    effect=list(latest(bank,calibrated(),programs,checks))
    save_table(Path(str(opt.prefix)+"_WIDTH.csv"),effect)
    for n in GROUPS:
        result=[r for r in effect if r["group"]==n]
        baseline=result[0]["issued"]
        print(n,baseline,len(result)-2,
              [v["omitted"] for v in result[1:-1] if v["issued"]!=baseline],
              result[-1]["issued"],result[-1]["why"])
