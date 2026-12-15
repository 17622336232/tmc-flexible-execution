"""Check the support for a change of reading width, without a dispatch.

Run on generic contracts *after* block 69. These are synthetic decisions.
Even if a template first appeared in block 66 its own flight is never
scored or predicted. The test frame, delegate, and costs are held fixed.
Only the history made available for width pricing is varied.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.referee import lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_history_refresh import BLOCKS
from scripts.flexed_v8_material_protocol import FORECAST_GROUPS,RELEASE_GROUPS,ARM
from scripts.flexed_v8_timing_protocol import services
from scripts.flexed_v8_material_protocol import trial,controls,mission_costs,read,history_path,PAIRS,BASE
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import Costs
from research.flexed_v8.paired_choice import Plan,Window,first_batch

PAST=BLOCKS+FORECAST_GROUPS+RELEASE_GROUPS
TEMPLATES=(("passage",66),("stock",68),("crack",69),("max",70),("both",71),("min",72),("named",73))


def lookup(history=PAST):
    """Match the exact reader instruction. Never screen on its response."""
    tags=defaultdict(set)
    for ix,n in enumerate(history):
        root=BASE/("row-cross%02d"%n)
        for m in ARM:
            for r in lines(root/m/"private/robot/model_calls.jsonl"):
                q=r["input"].get("question_photos") or []
                if q and all(v["view"].startswith("S") for v in q):
                    tags["layout-%02d"%ix].add(r["instructions_sha256"])
    return tags


def match(tags,key,series,clocks):
    """A support reduction removes an entire layout, including successes.

    Never silently drop an unknown instruction or mix shapes in a layout.
    """
    known={r["block"] for r in series}
    if any(len(tags.get(k,()))!=1 for k in known):
        raise ValueError("Partial instruction history")
    retain={k for k,v in tags.items() if v=={key}}
    return dict(two_views=[e for e in clocks if e["block"] in retain],
                series=[r for r in series if r["block"] in retain])


def prepare(n,*,budget=697.,hist=None):
    cfg=trial(n)
    ctrl=controls(cfg)
    spec=ctrl["inspection"]
    a=tuple("S"+str(i) for i in range(1,5))
    b=tuple("D"+str(i) for i in range(1,5))
    g=dict(stations(cfg["transfer"]["scene"],4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
    h=mission_costs(cfg,dict(read(cfg["history"]),two_views=read(history_path(cfg)),series=read(PAIRS)))
    if hist:
        h.update(hist)
    cost=Costs(g,h)
    dual=getattr(spec,"pair_sources",False)
    hints=(("blocked",False),) if dual and "blocked" in spec.properties else ()
    plan=Plan(a,b,False,False,True,True,True,getattr(spec,"single_target",False),
              hints,"sim",spec.collective,not dual,follow_implicit=True,width_implicit=True)
    return plan,Window("S1",budget,235.,13),spec,cost,ctrl["policy"],ctrl["timing_scope"]


def rows():
    data=dict(history=PAST,include_search=True,include_equipment=True)
    clocks=services(**data,include_writes=True)
    pairs=services(**data,paired=True)
    tags=lookup()
    for name,n in TEMPLATES:
        key=sha256(read_instruction(controls(trial(n))["inspection"]).encode()).hexdigest()
        for pattern,h in (("registered",None),
                          ("field",dict(two_views=clocks,series=pairs)),
                          ("reader",match(tags,key,pairs,clocks))):
            args=prepare(n,hist=h)
            plan,_,spec,costs,_,_=args
            field=spec.first if plan.gated else "blocked"
            if plan.named:
                field="identity_match"
            blocks=[r for r in costs.prior["series"] if r["field"]==field]
            env=[v for r in blocks for v in r["envelopes"]]
            vote=first_batch(*args)
            if vote["why"]=="calculation-limit":
                raise ValueError("Timed out during the diagnostic")
            risk=vote.get("service_risk",{})
            gain=[v["gain_s"] for v in vote.get("scores",{}).values()]
            yield dict(template=name,source=pattern,paired_layouts=len(blocks),pairs=len(env),
                       incomplete=sum(r["incomplete"] for r in blocks),
                       mismatched=sum(not v["matching"] for v in env),
                       mean_risk=round(risk["empirical"],8) if "empirical" in risk else "",
                       upper_risk=round(risk["risk_delta"],8) if risk else "",
                       lower_gain_s=round(max(gain),6) if gain else "",
                       reason=vote["why"],selected=vote["selected"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    opt=p.parse_args()
    results=list(rows())
    for r in results:
        print(*r.values())
    if opt.table:
        save_table(opt.table,results)
