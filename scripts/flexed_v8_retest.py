"""Question-by-question checks after a frozen, high-load retest.

Do not replace a changed reply. Distinguish projected headroom, actual
admission and a confirmed photograph on each of the five transitions.
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
from math import isfinite

from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data
from scripts.flexed_v8_milestones import stages
from scripts.flexed_v8_prefix_clock import branch
from scripts.flexed_v8_approach_check import alternatives,cut
from scripts.flexed_v8_mobile_integrity import timing_and_adoption


def connections(ep,cfg,g,inspection):
    """Which of the offered directed moves actually supported the report?"""
    jobs,body,_=clock_data(ep)
    steps={n:(a,b) for a,b,_,n in jobs}
    ev=lines(ep/"private/robot/scheduler.jsonl")
    active={v["step"]:v for v in ev if v["event"]=="advance" and v["site"].startswith("D")}
    confirmed={(r["step"],r["site"]):r for r in inspection["advances"]}
    result=[]
    for i,r in active.items():
        x=confirmed[i,r["site"]]
        a,b=steps[i]
        motion=next((q for q in body if q[0]>=r["t"] and q[2]=="move"),None)
        if not motion or motion[3]!=r["site"]:
            if g["strict"]:
                raise ValueError("No matching flight segment")
            continue
        if cfg["policy"].get("pause_shown") and not a<=motion[0]<b:
            raise ValueError("Launch committed after observable model return")
        result.append(dict(step=i,at=r["origin"],to=r["site"],delta_s=b-motion[0],
                           overlap_s=x["real_overlap_s"],adopted=x["delivered"] and g["strict"]))
    return result


def examine(ep):
    cfg=read(ep.parent/"registration.json")["config"]
    info=audit(ep,cfg)
    g=read(ep/"grade.json")
    audit_log=timing_and_adoption(ep,cfg,g)
    log=lines(ep/"private/robot/scheduler.jsonl")
    motions=connections(ep,cfg,g,audit_log)
    row=dict(method=ep.name,stages=stages(ep),moves=motions,
             trajectory=info["route"],wait_s=info["wait_s"],physical_s=info["body_s"],
             planned_calls=cfg["per_arm"],restricted_s=info["restricted_s"],cpu_ms=info["decision_ms"],
             actual_overlap_s=info["overlap_s"],credited_visits=info["adopted"],
             paired_arrivals=audit_log["id_legs"],joint_calls=len(audit_log["detail_pairs"]),
             held=[x["step"] for x in log if x.get("why")=="already-shown-unresolved"],
             changed=False,eligible=False,compared=False)
    proposals=[r for r in log if r["event"]=="released-order" and r.get("expanded")]
    if not proposals:
        row.update(cause="No authorized comparison on the entire remaining set")
        return row
    s,goal,goals,h,opt,d=cut(ep)
    baseline,updated=alternatives(s,goal,goals,h,opt)
    mode=ep.name in ("flexed","without-approach")
    expected=updated if ep.name=="flexed" else baseline
    if mode:
        if expected["selected"]!=d["selected"] and d.get("why") not in ("calculation-limit","not-admitted"):
            raise ValueError("Recorded controller differs at the same receipt boundary")
        if (expected["estimate"] is not None and "gain_s" in d.get("price",{}) and abs(
                d["price"]["gain_s"]-expected["estimate"])>.01):
            raise ValueError("Onboard and reconstructed quote disagree")
        if expected["proof"] and any(d["proof"][k]!=expected["proof"][k]
                for k in ("motion","sends","seconds")):
            raise ValueError("Price reduced the guaranteed reserve")
    path=list(d["due"])
    edges=[]
    for x,y in zip(path,path[1:]):
        used=[v for v in motions if v["at"]==x and v["to"]==y and v["adopted"]]
        edges.append(dict(at=x,to=y,direct_on_return=bool(used),
                          overlap_s=sum(v["overlap_s"] for v in used)))
    row.update(eligible=True,step=d["step"],suggested=goal,chosen=d["selected"],cause=d["why"],
        cut_s=cfg["deadline"]-s.remaining,remaining_s=s.remaining,remaining_flight_s=s.motion_left,
        remaining_calls=s.sends,old=baseline,new=updated,compared=updated["estimate"] is not None,
        changed=baseline["selected"]!=updated["selected"],forecast_edges=edges)
    return row


def study(group):
    root=BASE/group
    reg=root/"registration.json"
    cfg=read(reg)["config"]
    if (cfg["id"]!=group or cfg["study"]!="development" or not cfg["policy"].get("measured_approach")
            or not cfg["policy"].get("pause_shown")):
        raise ValueError("Not the paired development protocol")
    arms=cfg["order"]
    checks=[examine(root/m) for m in arms]
    replay=[]
    for name,row in zip(arms,checks):
        if not row["stages"]["passed"]:
            continue
        modes=["unchanged"]
        if name in ("without-approach","flexed"):
            modes.extend(["reverse","fixed-separate","fixed-fewest"])
        else:
            modes.extend(["flexed","without-approach"])
        for mode in modes:
            old=(mode=="without-approach" or mode=="reverse" and name=="flexed")
            key="flexed" if mode in ("reverse","without-approach") else mode
            settings=dict(measured_approach=not old) if key=="flexed" else None
            out=branch(root/name,key,settings=settings)
            replay.append(dict(test=mode,**out))
    return dict(control=digest(Path(__file__)),manifest=digest(reg),rows=checks,checks=replay,
                scope="Elapsed on the live trace. Clock-only processing does not predict an outcome after "
                      "the first unsupported interaction. Different responses do not identify treatment effects.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=study(args.group)
    write(args.out,result)
    for r in result["rows"]:
        print(r["method"],r["stages"]["passed"],r.get("suggested"),r.get("chosen"),
              r.get("cause"),r["changed"],len(r["moves"]))
    print(Counter((r["test"],r["supported"]) for r in result["checks"]))
