"""Fixed-work sensitivity of the first matched early and late grouped schedules.

Reprice all eligible surveyed groups on every observed compatible body.
Hold the same two granted tasks, order and final terminal pose.
The artificial all-overlap row is an opportunity bound, not another result.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from research.flexed_v8.frontier_batches import forecast
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_sweep_audit import stage
from scripts.flexed_v8_diagnostics import write


def clocks(ep,cfg):
    result,trace=stage(ep,cfg)
    if not result["passed"]:
        return dict(ok=False,arm=ep.name,reason="failed")
    record=lines(ep/"private/robot/model_calls.jsonl")
    jobs,body,_=clock_data(ep)
    # Only compare the return after the last regular front judged, two
    # close-ups on the common return, with directly admitted last leg.
    points=result["route"].split()
    n=cfg["count"]
    front=["S"+str(k+1) for k in range(n)]
    ids=[k for k in points if k.startswith("D")]
    if (points[:n]!=front or len(ids)!=2 or points[-3:]!=ids+["H"] or
            trace["milestones"]["earlier_ids"]):
        return dict(ok=False,arm=ep.name,reason="different-route")
    phases=defaultdict(list)
    for a,b,kind,site in body:
        phases[(kind,site)].append(b-a)
    count={len(phases["photo",site]) for site in front}
    if len(count)!=1 or not count<={1,2}:
        return dict(ok=False,arm=ep.name,reason="mixed-standbys")
    entry=phases["photo","H"][0]+phases["move",front[0]][0]+phases["photo",front[0]][0]
    legs=[phases["move",k][0]+phases["photo",k][0] for k in front[1:]]
    spare=[phases["photo",k][1] for k in front] if count=={2} else None
    d1=sum(phases["move",k][0] for k in points[n:-2])+phases["photo",ids[0]][0]
    d2=phases["move",ids[1]][0]+phases["photo",ids[1]][0]
    home=phases["move","H"][0]
    via=phases["move",points[n]][0] if points[n].startswith("via-") else 0.
    widths=[]
    spent=0
    for r in record[1:]:
        data=r["input"]
        if data["geometry"]["station"].startswith("D"):
            break
        names=[u["station"] for u in data.get("pending_surveys",[])] or [data["geometry"]["station"]]
        if names!=front[spent:spent+len(names)]:
            raise ValueError("Different outstanding evidence")
        widths.append(len(names))
        spent+=len(names)
    q=[b-a for a,b,*_ in jobs]
    close=q[1+len(widths):]
    if spent!=n or len(close) not in (1,2):
        raise ValueError("Unsupported number of follow-ups")
    return dict(ok=True,arm=ep.name,route=points,entry=entry,legs=legs,spares=spare,via=via,
                to_id=d1,transfer=d2,home=home,widths=widths,entry_service=q[0],front=q[1:1+len(widths)],
                detail=close,system=record[0]["instructions_sha256"],work=record[0]["output"].get("work"),
                decision_ms=result["decision_ms"],elapsed=result["elapsed_s"])


def replay(body,widths,services,close,initial,*,ideal=False,launch=(False,False,True,True,True)):
    """Time from H. Ignore setup and reporting overhead equally. Never omit shutters."""
    if widths==[1]*6:
        # Independent first-departure stress, restricted or unconstrained.
        t=sum(max(x,y) if enabled or ideal else x+y
              for x,y,enabled in zip(services,body["legs"],launch))
        t+=services[-1]-min(services[-1],body["via"])
    else:
        t=forecast(widths,body["legs"],body["spares"],lambda i,k:services[i])["seconds"]
    tail=body["transfer"]+close[0] if len(close)==1 else max(body["transfer"],close[0])+close[1]
    total=initial+body["entry"]+t+body["to_id"]+tail+body["home"]
    return dict(total_s=total,front_s=t,id_s=tail)


def population(h):
    ordered=[x["duration"] for x in h["ordered_fronts"] if x["status"]=="single"]
    def detail(n):
        return median(x["duration"] for x in h["mobile"] if x["role"]=="D" and x["status"]=="complete"
                      and x["n"]==n and not x["block"].endswith("/original"))
    return dict(one=[median(x[j] for x in ordered) for j in range(6)],
        pair=median(x["duration"] for x in h["adjacent_surveys"] if x["ok"]),
        triple=median(x["duration"] for x in h["triple_surveys"] if x["ok"]),
        terminal=median(x["duration"] for x in h["terminal_triples"] if x["ok"]),
        single=[detail(3),detail(4)],both=[median(x["duration"] for x in h["released_detail_pairs"] if x["ok"])])


def grid(arms,tariff):
    result=[]
    for name,uniform in (("fast",3.5),("mid",6.),("slow",9.),("historical",None)):
        for source in arms:
            if not source["spares"]:
                continue
            for widths in ([3,3],[1,3,2],[1,2,3],[2,2,2],[1]*6):
                pay=[]
                for i,k in enumerate(widths):
                    pay.append(uniform if uniform else tariff["one"][sum(widths[:i])] if k==1 else
                             tariff["pair"] if k==2 else tariff["terminal"] if i==len(widths)-1 else tariff["triple"])
                for how in ("single","both"):
                    detail=tariff[how] if not uniform else [uniform]*len(tariff[how])
                    for ideal in ((False,True) if widths==[1]*6 else (False,)):
                        result.append(dict(policy=name,body=source["arm"],widths=widths,ideal=ideal,ids=how,
                                   **replay(source,widths,pay,detail,uniform or 6.,ideal=ideal)))
    return result


def run():
    root=BASE/"row-dev16"
    manifest=read(root/"registration.json")
    cfg=manifest["config"]
    history=Path(cfg["history"])
    if digest(history)!=manifest["files"][str(history)]:
        raise ValueError("Pricing changed")
    tariff=population(read(history))
    arms=[clocks(root/k,cfg) for k in ("flexed","without-history","early-group","without-ordered","prefetch")]
    if (not all(q["ok"] for q in arms) or any(q["route"]!=arms[0]["route"] or q["system"]!=arms[0]["system"]
              or q["work"]!=arms[0]["work"] for q in arms)):
        raise ValueError("Not the same task and offer")
    matrix=grid(arms,tariff)
    return dict(script=digest(Path(__file__)),prior=digest(history),body_sources=arms,tariff=tariff,grid=matrix,
          scope="Six surveys and two released IDs. Fixed route. Uniform H. Separate hypothetical timing only.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=run()
    write(a.out,result)
    for r in result["grid"]:
        if r["body"]=="flexed" and r["policy"]=="historical":
            print(r["widths"],r["ids"],r["ideal"],round(r["total_s"],2))
