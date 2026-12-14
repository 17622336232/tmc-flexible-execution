"""Use only historical clocks and obligations actually known at each decision."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from research.flexed_v8.mobile import State
from research.flexed_v8 import many_released as route
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import audit,clock_data,BASE
from scripts.flexed_v8_mobile_integrity import timing_and_adoption


def cut(ep):
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    audit(ep,cfg)
    grade=read(ep/"grade.json")
    timing_and_adoption(ep,cfg,grade)
    old=Path(cfg["history"])
    if digest(old)!=reg["files"][str(old)]:
        raise ValueError("Prior changed")
    h=read(old)
    if any(str(ep.parent)+"/" in x for x in h["sources"]):
        raise ValueError("Same-case training")
    goals=lines(ep/"private/flight/flight.jsonl")[0]["goals"]
    checks=lines(ep/"private/robot/scheduler.jsonl")
    choices=[r for r in checks if r["event"]=="released-order" and r.get("expanded")]
    if len(choices)!=1:
        raise ValueError("Expected one complete survey boundary")
    r=choices[0]
    limit=read(ep/"result.json")["started"]+cfg["deadline"]
    q=lines(ep/"private/robot/model_calls.jsonl")
    step=r["step"]
    front=tuple(k for k in goals if k.startswith("S"))
    facts={}
    for v in checks:
        if v["event"]!="receipt" or v["call"]>step:
            continue
        for k in v["accepted"]:
            if k not in front:
                raise ValueError("The cut requires only outer assessments")
            result=q[v["call"]-1]["output"]
            values=[x["facts"]["cracked"] for x in result["records"]
                    if x["object_id"]==k and x["evidence_image_id"] in v["source_ids"]]
            if len(values)!=1 or type(values[0]) is not bool:
                raise ValueError("Front receipt is ambiguous")
            facts[k]=values[0]
    jobs,body,_=clock_data(ep)
    # Earliest reproducible start at this cut, after the last receipt.
    at=next(v["t"] for v in checks if v["event"]=="receipt" and v["call"]==step)
    motion=sum(b-a for a,b,kind,k in body if b<=at and kind=="move")
    if not jobs[step-1][1]<=at<=r["t"] or any(a<at<b for a,b,*_ in body):
        raise ValueError("Cut is not a free resource boundary")
    s=State(front,facts,r["at"],0.,limit-at,cfg["per_arm"]-step,0,cfg["motion_budget"]-motion)
    if route.available(s)!=tuple(r["due"]):
        raise ValueError("The cut includes unconfirmed jobs")
    return s,r["suggested"],goals,h,cfg["policy"],r


def alternatives(s,goal,goals,h,opt):
    samples=[]
    for enabled in (False,True):
        choice=route.choose(s,goal,goals,h,dict(opt,measured_approach=enabled),"flexed")
        price=choice.get("price",{})
        samples.append(dict(enabled=enabled,selected=choice["selected"],proof=choice.get("proof"),
                          why=choice["why"],estimate=price.get("gain_s"),checks=price.get("credit_checks"),
                          clock=price.get("approach_clock"),ms=1000*choice["compute_s"]))
    if samples[0]["proof"]!=samples[1]["proof"] or any(
            x["selected"]!=goal and not x["proof"]["ok"] for x in samples):
        raise ValueError("Price changed the feasible set")
    return samples


def analyze(ep):
    s,goal,goals,h,opt,r=cut(ep)
    primary=alternatives(s,goal,goals,h,opt)
    old=primary[0]
    if (not opt.get("measured_approach") and ep.name=="flexed" and
            (old["selected"]!=r["selected"] or abs(old["estimate"]-r["price"]["gain_s"])>1e-5)):
        raise ValueError("Recorded choice cannot be reconstructed")
    grid=[]
    for n in range(3,len(s.order)+1):
        for mask in combinations(s.order,n):
            f={k:k in mask for k in s.order}
            state=replace(s,facts=f)
            for suggestion in route.available(state):
                picks=alternatives(state,suggestion,goals,h,opt)
                grid.append(dict(positive=mask,suggested=suggestion,changed=picks[0]["selected"]!=picks[1]["selected"],
                               old=picks[0]["selected"],updated=picks[1]["selected"],
                               budget_ok=bool((picks[0]["proof"] or {}).get("ok")),ms=max(a["ms"] for a in picks)))
    probe=[]
    cert=old["proof"]
    for kind,value in (("remaining",cert["seconds"]),("remaining",s.remaining),
                       ("remaining",s.remaining+8.),("sends",cert["sends"]-1),("motion_left",cert["motion"])):
        revised=replace(s,**{kind:value})
        a,b=alternatives(revised,goal,goals,h,opt)
        probe.append(dict(key=kind,value=value,before=a["selected"],after=b["selected"],
                          why=b["why"],admitted=b["proof"]["ok"]))
    locked=dict(opt,measured_approach=True)
    lost=[route.estimate(s,goal,route.available(s),h,goals,locked,withhold=(i,))["gain_s"]
          for i in range(len(s.work())-1)]
    window=[]
    for t in (31.99,32.,32.01,43.48,43.49,50.,51.):
        times=alternatives(replace(s,remaining=720-t),goal,goals,h,opt)
        window.append(dict(elapsed_s=t,old=times[0]["selected"],revised=times[1]["selected"]))
    return dict(program=digest(Path(__file__)),source=digest(ep/"digests.json"),lost_one_s=lost,
                elapsed_checks=window,
                remaining=s.remaining,sends=s.sends,motion=s.motion_left,suggested=goal,choices=primary,
                menu=grid,thresholds=probe,scope="Only the original cut is observed. All released subsets "
                "and suggested starting positions are sensitivity controls on the same predecision clocks. "
                "No new image, automatic approval or task outcome.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=analyze(BASE/"row-pressure05"/"flexed")
    write(args.out,rows)
    print(len(rows["menu"]),sum(k["changed"] for k in rows["menu"]),max(k["ms"] for k in rows["menu"]))
    print(rows["thresholds"])
