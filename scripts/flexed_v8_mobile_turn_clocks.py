"""Post-outcome clocks at a common physical stop. Never imported by a policy."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path
from statistics import median
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_clocks import model,transfer
from scripts.flexed_v8_mobile_analysis import overlap_at,STANDARD


def suffix(ep,cut,receipt,required):
    """Subtract only elapsed work at a quiescent boundary."""
    if (not cut or any(a<cut<b for a,b,_,_ in ep["action"]+ep["services"])
            or ep["services"][receipt-1][1]>cut):
        raise ValueError("Not a legitimate cut")
    q=ep["services"][receipt:]
    act=[v for v in ep["action"] if v[0]>=cut]
    if any(a<cut for a,_,_,_ in q):
        raise ValueError("Earlier service included in suffix")
    durations={ep["roles"][i]:b-a for a,b,_,i in q if ep["roles"][i]}
    keys=[k for tag in durations for k in tag.split("+")]
    if len(set(keys))!=len(keys) or set(keys)!=set(required):
        raise ValueError("Different obligations")
    run=transfer(ep,ep["durations"])
    original=run["seconds"]-(cut-ep["start"])
    wait=sum(b-a for a,b,_,_ in q)-overlap_at(q,act,ep["name"])
    base=dict(ep,services=q,action=act,durations=durations,gross=original-wait)
    result=transfer(base,durations)
    if not isclose(result["seconds"],original,abs_tol=1e-6):
        raise ValueError("Could not reproduce original suffix")
    return base


def cut(ep,cfg,site,unresolved):
    d=model(ep,cfg)
    result=read(ep/"result.json")
    if d.get("reason") or not result.get("started"):
        raise ValueError("Only complete measurements for route sensitivity")
    d["start"]=result["started"]
    events=lines(ep/"private/robot/scheduler.jsonl")
    seen=[r for r in events if r["event"]=="receipt" and set(r["remaining"])==set(unresolved)]
    if len(seen)!=1 or seen[0]["violations"] or seen[0]["conflict"]:
        raise ValueError("Ambiguous remaining work")
    r=seen[0]
    advance,=[z for z in events if z["event"]=="advance" and z["step"]==r["call"] and z["site"]==site]
    photo=next(e for e in lines(ep/"private/flight/flight.jsonl") if e["event"]=="camera_end"
               and e["key"]==site and e["t"]>=advance["t"])
    instant=max(photo["t"],r["t"])
    before=set(k for v in events if v["event"]=="receipt" and v["call"]<=r["call"] for k in v["accepted"])
    required=set(read(ep/"grade.json")["evidence"])-before
    remainder=suffix(d,instant,r["call"],required)
    return remainder,dict(elapsed=instant-d["start"],through=r["call"],
        issued=len(remainder["services"]),first_read=next(iter(remainder["durations"])),
        required=sorted(required),actual=transfer(remainder,remainder["durations"]),
        flight=sum(b-a for a,b,k,_ in remainder["action"] if k=="move"),
        camera=sum(b-a for a,b,k,_ in remainder["action"] if k=="photo"),
        fixed={str(x):transfer(remainder,{key:x for key in remainder["durations"]})["seconds"] for x in STANDARD})


def run(group):
    from research.flexed_v8.recourse import timing
    from research.flexed_v8.mobile import Costs
    cfg=read(group/"registration.json")["config"]
    if cfg["id"]!="row-dev12":
        raise ValueError("This matched stop analysis is specific to the three historical paths")
    arms=["flexed","without-detail-merge","without-history"]
    data={}
    for k in arms:
        path=group/k
        data[k]=cut(path,cfg,"S4",{"S4","S5","S6","D2"})
    if len({tuple(d["required"]) for _,d in data.values()})!=1:
        raise ValueError("Different final work")
    history=Path(cfg["history"])
    if read(group/"registration.json")["files"][str(history)]!=digest(history):
        raise ValueError("Changed clock source")
    h=read(history)
    c=Costs({},h)
    support=timing(c,3,cfg["policy"]["min_rows"])
    packets=[r["duration"] for r in h["adjacent_surveys"] if r["ok"]]
    if len(packets)!=len(h["adjacent_surveys"]):
        raise ValueError("Cannot use an unsuccessful packet as a clock")
    names=["+".join(sorted(("D2","S4"))),"+".join(("S4","S5"))]
    def counterfactual(arm,t,q):
        targets={}
        for key in data[arm][0]["durations"]:
            if key==names[1]:
                targets[key]=q
            elif key==names[0] or "+" not in key:
                # Favour the immediate co-read. A bonus answer for the
                # retained S4 adds no delay to D2 in this sensitivity.
                targets[key]=t[1] if key.startswith("D") else t[0]
            else:
                raise ValueError("Unsupported reading pattern")
        return transfer(data[arm][0],targets)["seconds"]
    cases=[]
    for name,clk in zip(support["names"],support["blocks"]):
        for q in (min(packets),median(packets),max(packets)):
            cases.append(dict(block=name,role_seconds=clk,whole_pair=q,
                           times={m:counterfactual(m,clk,q) for m in arms}))
    differences={}
    for ref in arms[:-1]:
        values=[x["times"][ref]-x["times"][arms[-1]] for x in cases]
        differences[ref]=dict(minimum=min(values),maximum=max(values),median=median(values),
                              earlier=sum(v>0. for v in values),later=sum(v<0. for v in values))
    summary=dict(actual={k:pair[1] for k,pair in data.items()},role_blocks=len(support["blocks"]),
        pair_costs=[min(packets),median(packets),max(packets)],differences=differences)
    return dict(summary=summary,sensitivity=cases,registration=digest(group/"registration.json"),
                sources={k:digest(group/k/"digests.json") for k in arms},script=digest(Path(__file__)),
                scope="Preserve all observed actions and their original launch delays. Hypothetical role clocks on already passed suffixes. No redecisions, no new paired outcomes, no new task successes.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("group",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    result=run(args.group)
    write(args.out,result)
    print(result["summary"])
