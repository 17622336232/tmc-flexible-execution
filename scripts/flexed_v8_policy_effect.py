"""Identify interventions without importing a verdict into any decision.

Only previously authenticated two-item suggestions with real delegation
receive counterfactual decisions. Evaluate every option on the same
ordinary pose, clock and remaining tasks before attaching its later effects.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

from research.flexed_v8 import landed_order,released_order
from research.flexed_v8.mobile import State,shell
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_choice_points import available
from scripts.flexed_v8_packet_replay import verified
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data


def switches(s,goal,g,h,opt):
    """Raw choice and feasibility before any live map admission or measurement."""
    rule=landed_order.choose
    d={"original":dict(suggested=goal,selected=goal,why="issued"),
       "nearest":rule(s,goal,g,h,opt,"nearest"),
       "home_last":rule(s,goal,g,h,opt,"home-last"),
       "prior_release":released_order.choose(s,goal,g,h,opt,"flexed")}
    for k,clocks,parts in (("envelope",False,False),("no_parts",True,False),
                             ("no_pairs",False,True),("both",True,True)):
        d[k]=rule(s,goal,g,h,dict(opt,pair_read_clocks=clocks,price_directed_parts=parts),"flexed")
    picked={k:v["selected"] for k,v in d.items()}
    reason={k:v["why"] for k,v in d.items()}
    gain={k:q.get("price",{}).get("gain_s") for k,q in d.items()}
    current=picked["both"]
    return dict(chosen=picked,reason=reason,price=gain,
        paired_clock_used="credited_leg" in d["both"].get("price",{}),
        differences={k:current!=v for k,v in picked.items()})


def grid(goals,h,opt,pose="S6"):
    """Fully disclosed counterfactual pairs. No unknown field is set in a live ledger."""
    sites=tuple(k for k in goals if k.startswith("S"))
    rows=[]
    for i,j in combinations(sites,2):
        facts={k:k in (i,j) for k in sites}
        state=State(sites,facts,pose,0.,683.,11,4,212.)
        for suggestion in state.work():
            record=switches(state,suggestion,goals,h,opt)
            rows.append(dict(sites=[i,j],suggestion=suggestion,**record))
    return dict(rows=rows,at=pose,count=len(rows),paired_quoted=sum(v["paired_clock_used"] for v in rows),
        changes={k:sum(v["differences"][k] for v in rows) for k in rows[0]["chosen"]})


def before(ep,h,opt):
    check=verified(ep)
    record=available(ep)
    base={k:record.get(k) for k in ("method","call","reason","suggested","actual_at","question_at",
                                   "order_granted","return_granted","due","same_grant")}
    n=record.get("call")
    if not n:
        return base
    q=lines(check("private/robot/model_calls.jsonl"))[n-1]
    action=q["output"].get("action") or {}
    base.update(immediate=action.get("immediate") is True,action=action.get("type"),
                report=bool(q["output"].get("report")))
    if record["reason"]!="authorized":
        return base
    g=lines(check("private/flight/flight.jsonl"))[0]["goals"]
    prefix=[v for v in lines(check("private/robot/scheduler.jsonl")) if v.get("call",n)<=n]
    now=next(v for v in prefix if v.get("call")==n and v["event"]=="receipt")
    earlier={k for v in prefix if v["event"]=="receipt" for k in v["accepted"] if k.startswith("D")}
    if earlier or tuple(now["offer"])!=tuple(k for k in g if k.startswith("S")):
        return dict(base,reason="different prior coverage")
    visible=record["observed"]
    state=State(tuple(now["offer"]),{k:k in {shell(d) for d in record["due"]} for k in now["offer"]},
                visible["at"],0.,visible["seconds_left"],visible["sends_left"],len(q["image_sha256"]),
                visible["motion_left"])
    if set(state.work())!=set(record["due"]):
        raise ValueError("Different choice set")
    return dict(base,decision=switches(state,record["suggested"],g,h,opt),cut=now["t"])


def after(ep,choice):
    check=verified(ep)
    grade=read(check("grade.json"))
    events=lines(check("private/robot/scheduler.jsonl"))
    jobs,moves,_=clock_data(ep)
    n=choice.get("call")
    decisions=[r for r in events if r["event"] in ("landed-order","released-order")]
    confirmed=[r for r in decisions if r.get("selected") and r["selected"]!=r["suggested"]]
    report=dict(pass_ok=grade["strict"],actual=grade["elapsed_s"],verified_order=[])
    if not n:
        if confirmed:
            raise ValueError("No place for this order change")
        return dict(choice,**report)
    when=next(r["t"] for r in events if r["event"]=="receipt" and r["call"]==n)
    stations=[(k,a,b) for a,b,z,k in moves if z=="move" and a>=when and k.startswith("D")]
    report["visits"]=[k for k,_,_ in stations]
    for e in confirmed:
        if (not choice.get("decision") or e["step"]!=n or not stations or stations[0][0]!=e["selected"]
               or choice.get("immediate") or choice["suggested"]!=e["suggested"]):
            raise ValueError("Reordering without live consent or confirmed movement")
        site=e["selected"]
        evidence=grade["evidence"].get(site,{})
        adopted=bool(grade["strict"] and evidence.get("call",0)>n and
                    evidence.get("camera",0)>=stations[0][2] and
                    all(v in grade["evidence"] for v in choice["due"]))
        report["verified_order"].append(dict(first=site,at=e.get("via",e["at"]),why=e["why"],adopted=adopted,
                                            observed_ms=1000*e["compute_s"]))
    if choice.get("decision"):
        predicted=choice["decision"]["chosen"]
        report["local_effect"]=dict(actual_rule=decisions[0].get("evaluated") if decisions else None,
              paid=bool(decisions),chosen=decisions[0]["selected"] if decisions else None,
              forecast=predicted["both"],same_nearest=predicted["nearest"]==predicted["both"],
              pair_required=predicted["no_pairs"]!=predicted["both"],
              parts_required=predicted["no_parts"]!=predicted["both"])
    return dict(choice,**report)


def study(folder):
    file=folder/"registration.json"
    reg=read(file)
    cfg=reg["config"]
    hfile=Path(cfg["history"])
    if (not all((folder/k/"digests.json").exists() for k in cfg["order"]) or cfg["id"]!=folder.name
            or digest(hfile)!=reg["files"][str(hfile)] or not cfg["policy"].get("uniform_pair_policy")):
        raise ValueError("Must use a sealed development block with the matching price policy")
    h=read(hfile)
    if any(str(folder)+"/" in k for k in h["sources"]):
        raise ValueError("Current block in historical evidence")
    arms=[folder/k for k in cfg["order"] if k not in ("original","typefly","srdrone")]
    rows=[before(ep,h,cfg["policy"]) for ep in arms]
    return dict(rows=[after(ep,row) for ep,row in zip(arms,rows)],registry=digest(file),
         source=digest(Path(__file__)),history=digest(hfile),
         scope="A counterfactual choice after an actual grant does not supply its physical admission, "
               "alternative model response, grade or end-to-end time. Reject attribution when the choice agrees.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--grid",action="store_true")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    folder=BASE/a.group
    if a.grid:
        reg=read(folder/"registration.json")
        cfg=reg["config"]
        path=Path(cfg["history"])
        if digest(path)!=reg["files"][str(path)] or not cfg["policy"].get("uniform_pair_policy"):
            raise ValueError("Changed sources")
        # Fixed public template only. No observations from an ongoing task.
        g=dict(reg["goals"],H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
        h=read(path)
        results={k:grid(g,h,cfg["policy"],k) for k in ("S6","S4")}
        for k,v in results.items():
            print(k,v["changes"],v["paired_quoted"])
        write(a.out,dict(grids=results,registry=digest(folder/"registration.json"),
             program=digest(Path(__file__)),scope="Synthetic fully revealed pairs, not online outcomes."))
    else:
        result=study(folder)
        write(a.out,result)
        for r in result["rows"]:
            print(r["method"],r["reason"],r.get("suggested"),r.get("visits"),r.get("local_effect"))
